// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.
// Copyright (C) 2026, BigVision LLC, all rights reserved.
// Third party copyrights are property of their respective owners.

#include "precomp.hpp"
#include "net_impl.hpp"
#include "adjacency_graph.hpp"

namespace cv { namespace dnn {

bool isIdentityCast2(const Layer* layer, int inType0, int inType1);
bool getSimpleMatMulInfo(const Layer* layer, bool& transA, bool& transB, float& alphaOut);
bool getLastAxisSoftmaxInfo(const Layer* layer, float& scaleOut);

CV__DNN_INLINE_NS_BEGIN

using std::vector;

namespace {

void firstConsumerOf(const vector<Ptr<LayerInfo> >& prog, int nargs,
                     vector<int>& firstConsumer)
{
    firstConsumer.assign((size_t)nargs, -1);
    for (size_t j = 0; j < prog.size(); j++) {
        if (!prog[j]) continue;
        for (Arg in : prog[j]->inputs) {
            if (in.idx > 0 && in.idx < nargs && firstConsumer[in.idx] < 0)
                firstConsumer[in.idx] = (int)j;
        }
    }
}

void producerOf(const vector<Ptr<LayerInfo> >& prog, int nargs, vector<int>& producer)
{
    producer.assign((size_t)nargs, -1);
    for (size_t j = 0; j < prog.size(); j++) {
        if (!prog[j]) continue;
        for (Arg out : prog[j]->outputs) {
            if (out.idx > 0 && out.idx < nargs)
                producer[out.idx] = (int)j;
        }
    }
}

class ChainFuser
{
public:
    ChainFuser(Net::Impl& net, const Ptr<Graph>& graph, const vector<int>& usecounts,
               bool transformLayoutOnly)
        : net_(net), graph_(graph), usecounts_(usecounts),
          transformLayoutOnly_(transformLayoutOnly)
    {
        CV_Assert((int)usecounts_.size() == (int)net_.args.size());
        claimed_.assign(prog().size(), false);
        const int inputNode = arena_.internNode(FusionEltwiseOp::INPUT, {});
        CV_Assert(inputNode == 0);
    }
    ChainFuser(const ChainFuser&) = delete;
    ChainFuser& operator=(const ChainFuser&) = delete;

    bool fuse()
    {
        collectChains();
        if (chains_.empty())
            return false;
        freezeArena();
        fuseLongestChains();
        if (nfused_ == 0)
            return false;
        dropAbsorbedLayers();
        return true;
    }

private:
    //! A per-channel constant the chain carries. Its slot id is the index here, and the
    //! arena interns that id, so slots are only ever appended or trimmed off the end.
    struct ConstSlot
    {
        Mat   buf;
        Arg   arg;            //!< default when the layer owns the data
        uchar perChannel = 0; //!< 1 varies along the channel axis, 0 along the last
    };

    struct ChainCandidate
    {
        vector<int> layerIdx;
        vector<int> rootAfterStep;
        vector<ConstSlot> constSlots;
        //! First step's kernel; a chain that lands at one step runs it instead of the DAG.
        FusionKernel singleStepKernel;
        //! Live tensors the steps read, in the order their slots were handed out.
        vector<Arg> tensorArgs;
    };

    const vector<Ptr<LayerInfo> >& prog() const { return graph_->prog(); }

    bool isFusableConstArg(Arg a, bool& isScalar, float& scalarVal) const
    {
        if (!net_.isConstArg(a))
            return false;
        Mat t = net_.argTensor(a);
        if (t.total() == 1) {
            if (t.type() == CV_32F) { isScalar = true; scalarVal = t.ptr<float>()[0]; return true; }
            if (t.type() == CV_64F) { isScalar = true; scalarVal = (float)t.ptr<double>()[0]; return true; }
            return false;
        }
        if (t.type() != CV_32F)
            return false;
        int nonUnit = 0;
        for (int d = 0; d < t.dims; d++)
            if (t.size[d] != 1) nonUnit++;
        if (nonUnit != 1)
            return false;
        isScalar = false;
        return true;
    }

    //! [C,1,1] / [1,C,1,1] lies on the channel axis only when @p flow is 4D.
    uchar onChannelAxis(Arg constArg, Arg flow) const
    {
        Mat t = net_.argTensor(constArg);
        int d = t.dims;
        if (!(d == 3 || (d == 4 && t.size[0] == 1)) || t.size[d-2] != 1 || t.size[d-1] != 1)
            return 0;
        return isRank4(flow) ? 1 : 0;
    }

    //! Intermediates have no shape at fusion time, so the rank is taken from the declared shape
    //! reached through ops that keep their input's rank; anything else counts as unknown.
    bool isRank4(Arg a) const
    {
        for (int last = (int)prog().size();;) {
            int dims = net_.argData(a).shape.dims;
            if (dims > 0)
                return dims == 4;
            int p = a.idx > 0 && a.idx < (int)producerOf_.size() ? producerOf_[a.idx] : -1;
            if (p < 0 || p >= last)
                return false;
            last = p;
            const LayerInfo* l = prog()[p].get();
            int next = -1;
            if (dynamic_cast<const NaryEltwiseLayer*>(l)) {
                // with constants of rank <= 4 only, the output keeps the other input's rank
                for (size_t k = 0; k < l->inputs.size(); k++) {
                    if (!net_.isConstArg(l->inputs[k]))
                        next = next < 0 ? (int)k : INT_MAX;
                    else if (net_.argTensor(l->inputs[k]).dims > 4)
                        return false;
                }
            } else if (keepsRank(l)) {
                next = 0;
            }
            if (next < 0 || next >= (int)l->inputs.size())
                return false;
            a = l->inputs[next];
        }
    }

    static bool keepsRank(const LayerInfo* l)
    {
        return dynamic_cast<const Conv2Layer*>(l) || dynamic_cast<const ConvTranspose2Layer*>(l) ||
               dynamic_cast<const Concat2Layer*>(l) || dynamic_cast<const MaxPoolLayer*>(l) ||
               dynamic_cast<const AveragePoolLayer*>(l) || dynamic_cast<const LpPoolLayer*>(l) ||
               dynamic_cast<const PoolingLayer*>(l) || dynamic_cast<const BatchNorm2Layer*>(l) ||
               dynamic_cast<const ActivationLayer*>(l);
    }

    //! Releases the slots a refused step claimed, so the next step's ids start where it did.
    static void dropSlotsAfter(ChainCandidate& c, size_t keepBufs, size_t keepTensors)
    {
        c.constSlots.resize(keepBufs);
        c.tensorArgs.resize(keepTensors);
    }

    //! The slot @p a occupies in the chain's live-tensor list, adding it if new.
    static int tensorSlotFor(Arg a, ChainCandidate& c)
    {
        for (size_t k = 0; k < c.tensorArgs.size(); k++) {
            if (c.tensorArgs[k].idx == a.idx)
                return (int)k;
        }
        c.tensorArgs.push_back(a);
        return (int)c.tensorArgs.size() - 1;
    }

    //! Producer must precede @p anchor and the arg must not be a graph output. No type check:
    //! an intermediate's ArgData is filled only at run time, so a gate here rejects them all.
    //! The TransformLayout pass also takes a graph input (no producer), e.g. a skip connection.
    bool isFusableTensorArg(Arg a, size_t anchor) const
    {
        if (a.idx <= 0 || a.idx >= (int)producerOf_.size())
            return false;
        const int prod = producerOf_[a.idx];
        if ((prod < 0 && !transformLayoutOnly_) || prod >= (int)anchor)
            return false;
        return externalArgs_.find(a.idx) == externalArgs_.end();
    }

    //! The slot @p a occupies in the chain's per-channel buffer list, adding it if new.
    int bufferSlotFor(Arg a, uchar perChannel, ChainCandidate& c) const
    {
        // Owned buffers park Arg() in the table, so a real input must never match one.
        CV_DbgAssert(a.idx != 0);
        for (size_t k = 0; k < c.constSlots.size(); k++) {
            if (c.constSlots[k].arg.idx == a.idx && c.constSlots[k].perChannel == perChannel)
                return (int)k;
        }
        c.constSlots.push_back({net_.argTensor(a), a, perChannel});
        return (int)c.constSlots.size() - 1;
    }

    //! Per-channel data the layer folded into its members has no Arg, so it is slotted here
    //! and its ids join the ones readConstOperand() took from the layer's inputs.
    static bool addOwnedBuffers(const FusionOps* ops, Layer* l, ChainCandidate& c,
                                ConstOperand& out)
    {
        if (!ops->ownedBuffers)
            return true;
        std::vector<Mat> owned;
        if (!ops->ownedBuffers(l, owned))
            return false;
        if (out.count + (int)owned.size() > ConstOperand::MAX_CONSTS)
            return false;
        for (const Mat& buf : owned) {
            c.constSlots.push_back({buf, Arg(), 1});
            out.consts[out.count++].bufferId = (int)c.constSlots.size() - 1;
        }
        return true;
    }

    bool readConstOperand(const Ptr<LayerInfo>& L, Arg cur, ChainCandidate& c,
                          ConstOperand& out, size_t anchor, bool acceptsTensors) const
    {
        vector<Arg> sideInputs;
        for (Arg in : L->inputs) {
            if (in.idx == cur.idx || in.idx == 0)
                continue;
            sideInputs.push_back(in);
        }
        if (sideInputs.empty())
            return true;
        if (sideInputs.size() > (size_t)ConstOperand::MAX_CONSTS)
            return false;

        out.flowIsFirstInput = !L->inputs.empty() && L->inputs[0].idx == cur.idx;

        for (size_t i = 0; i < sideInputs.size(); i++) {
            bool isScalar = false;
            float scalarVal = 0.f;
            if (isFusableConstArg(sideInputs[i], isScalar, scalarVal)) {
                if (isScalar)
                    out.consts[i].value = scalarVal;
                else
                    out.consts[i].bufferId = bufferSlotFor(sideInputs[i],
                                                           onChannelAxis(sideInputs[i], cur), c);
                continue;
            }
            if (!acceptsTensors || !isFusableTensorArg(sideInputs[i], anchor))
                return false;
            out.consts[i].tensorId = tensorSlotFor(sideInputs[i], c);
        }
        out.count = (int)sideInputs.size();
        return true;
    }

    void growChain(size_t anchor, bool acceptsTensors, ChainCandidate& c)
    {
        CV_Assert(!arenaPtr_);

        int chainRoot = 0;
        Arg curArg = prog()[anchor]->outputs[0];
        int producer = (int)anchor;

        while (curArg.idx > 0 && curArg.idx < (int)usecounts_.size() &&
               usecounts_[curArg.idx] == 1) {
            const int j = firstConsumer_[curArg.idx];
            if (j <= producer || j >= (int)prog().size() || claimed_[j])
                break;

            const Ptr<LayerInfo>& L = prog()[j];
            if (!L || L->outputs.size() != 1 || L->subgraphs())
                break;
            Layer* l = dynamic_cast<Layer*>(L.get());
            if (!l)
                break;

            if (arena_.size() >= (size_t)FUSION_MAX_ARENA_NODES) {
                CV_LOG_DEBUG(NULL, cv::format("[fusion] arena full (%d nodes), chain truncated",
                                              (int)arena_.size()));
                break;
            }

            const FusionOps* ops = fusionOpsFor(l);
            if (!ops || !ops->unfold)
                break;

            const size_t savedBufs = c.constSlots.size();
            const size_t savedTensors = c.tensorArgs.size();
            ConstOperand side;
            LayerMath r;
            if (!readConstOperand(L, curArg, c, side, anchor, acceptsTensors) ||
                !addOwnedBuffers(ops, l, c, side) ||
                !ops->unfold(l, r, side)) {
                dropSlotsAfter(c, savedBufs, savedTensors);
                break;
            }

            if (r.nodeCount() == 0) {
                // A kernel is the whole expression, so it can only be a chain's sole step.
                // chainRoot stays the arena's INPUT node, which is what extract() returns.
                if (!r.kernel.fn || !c.rootAfterStep.empty()) {
                    dropSlotsAfter(c, savedBufs, savedTensors);
                    break;
                }
                c.singleStepKernel = r.kernel;
                c.rootAfterStep.push_back(chainRoot);
                c.layerIdx.push_back(j);
                break;
            }

            const int next = fusion::instantiate(arena_, chainRoot, r);
            if (next < 0 || fusion::detail::markLive(arena_.graph(), next, reachScratch_) > FUSION_MAX_EXPR_NODES) {
                dropSlotsAfter(c, savedBufs, savedTensors);
                break;
            }

            CV_DbgAssert(next > chainRoot);
            if (c.rootAfterStep.empty())
                c.singleStepKernel = r.kernel;
            chainRoot = next;
            c.rootAfterStep.push_back(next);
            c.layerIdx.push_back(j);
            curArg = L->outputs[0];
            producer = j;
        }
    }

    void collectChains()
    {
        const int nargs = (int)net_.args.size();
        firstConsumerOf(prog(), nargs, firstConsumer_);
        producerOf(prog(), nargs, producerOf_);
        for (Arg out : graph_->outputs())
            externalArgs_.insert(out.idx);

        for (size_t i = 0; i < prog().size(); i++) {
            const Ptr<LayerInfo>& L = prog()[i];
            if (!L || claimed_[i])
                continue;
            if (L->outputs.size() != 1 || L->subgraphs())
                continue;
            Layer* anchor = dynamic_cast<Layer*>(L.get());
            if (!anchor)
                continue;
            // A layer that cannot take anything on is no use as the head of a chain.
            const FusionOps* anchorOps = fusionOpsFor(anchor);
            if (!anchorOps || !anchorOps->absorb)
                continue;
            // Conv also takes tensor operands, but it was already offered its chains before
            // the snapshot; after useBlockLayout() only the new TransformLayout nodes are.
            if (transformLayoutOnly_ && !dynamic_cast<TransformLayoutLayer*>(anchor))
                continue;

            ChainCandidate c;
            c.layerIdx.push_back((int)i);
            growChain(i, anchorOps->acceptsTensorOperands, c);

            if (c.rootAfterStep.empty())
                continue;
            for (int n : c.layerIdx)
                claimed_[n] = true;
            chains_.push_back(c);
        }
    }

    //! Carries a kernel when there is no expression. The lone INPUT node is an identity,
    //! so this is only ever built with a kernel attached.
    void freezeArena()
    {
        arenaPtr_ = arena_.sharedGraph();
    }

    void fuseLongestChains()
    {
        dropped_.assign(prog().size(), false);

        for (ChainCandidate& c : chains_) {
            const Ptr<LayerInfo>& anchorInfo = prog()[c.layerIdx[0]];
            Layer* sink = dynamic_cast<Layer*>(anchorInfo.get());
            if (!sink)
                continue;

            const FusionOps* sinkOps = fusionOpsFor(sink);
            if (!sinkOps || !sinkOps->absorb)
                continue;

            vector<Mat> constBufs;
            vector<uchar> constBufPerChannel;
            constBufs.reserve(c.constSlots.size());
            constBufPerChannel.reserve(c.constSlots.size());
            for (const ConstSlot& s : c.constSlots) {
                constBufs.push_back(s.buf);
                constBufPerChannel.push_back(s.perChannel);
            }

            size_t accepted = 0;
            Ptr<AdjacencyGraph> expr;
            for (size_t n = c.rootAfterStep.size(); n >= 1; n--) {
                expr = fusion::extract(*arenaPtr_, c.rootAfterStep[n - 1],
                                       constBufs, constBufPerChannel, c.tensorArgs);
                if (!expr)
                    continue;
                if (n == 1)
                    expr->kernel = c.singleStepKernel;
                if (sinkOps->absorb(sink, expr)) {
                    accepted = n;
                    break;
                }
            }
            if (accepted == 0) {
                CV_LOG_DEBUG(NULL, cv::format("[fusion] refused %s (+%d)",
                                              anchorInfo->type.c_str(),
                                              (int)c.rootAfterStep.size()));
                continue;
            }

            // Wired on here rather than in absorb(), which the retry loop above may call
            // more than once per chain.
            for (Arg t : expr->tensorArgs)
                anchorInfo->inputs.push_back(t);

            anchorInfo->outputs[0] = prog()[c.layerIdx[accepted]]->outputs[0];
            for (size_t k = 1; k <= accepted; k++)
                dropped_[c.layerIdx[k]] = true;
            nfused_++;

            CV_LOG_DEBUG(NULL, cv::format("[fusion] FUSED %s +%d of %d",
                                          anchorInfo->type.c_str(),
                                          (int)accepted, (int)c.rootAfterStep.size()));
        }
    }

    void dropAbsorbedLayers()
    {
        const size_t nops = prog().size();
        vector<Ptr<LayerInfo> > newprog;
        newprog.reserve(nops);
        for (size_t i = 0; i < nops; i++) {
            if (!dropped_[i] && prog()[i])
                newprog.push_back(prog()[i]);
        }
        graph_->setProg(newprog);

        CV_LOG_DEBUG(NULL, cv::format("fuseChains: fused %d chain(s) in graph '%s', arena %d nodes",
                                      nfused_, graph_->name().c_str(), (int)arenaPtr_->size()));
    }

    Net::Impl& net_;
    const Ptr<Graph>& graph_;
    const vector<int>& usecounts_;
    const bool transformLayoutOnly_;

    AdjacencyGraphBuilder arena_;
    Ptr<AdjacencyGraph>   arenaPtr_;
    vector<int>        firstConsumer_, producerOf_;
    std::set<int>      externalArgs_;
    vector<bool>       claimed_, dropped_;
    vector<ChainCandidate>  chains_;
    vector<char>       reachScratch_;
    int nfused_ = 0;
};

bool fuseChainsInGraph(Net::Impl& net, const Ptr<Graph>& graph,
                       const vector<int>& usecounts, bool transformLayoutOnly)
{
    if (!graph)
        return false;

    bool subFused = false;
    for (const Ptr<LayerInfo>& layer : graph->prog()) {
        if (!layer) continue;
        if (vector<Ptr<Graph> >* subs = layer->subgraphs()) {
            for (Ptr<Graph>& g : *subs) {
                if (fuseChainsInGraph(net, g, usecounts, transformLayoutOnly))
                    subFused = true;
            }
        }
    }

    vector<int> recounted;
    if (subFused)
        net.useCounts(recounted);

    ChainFuser fuser(net, graph, subFused ? recounted : usecounts, transformLayoutOnly);
    const bool fusedHere = fuser.fuse();
    return fusedHere || subFused;
}

} // namespace

void collectProtectedArgs(const Ptr<Graph>& g, std::set<int>& out, bool collectAllInputs)
{
    if (!g)
        return;
    for (Arg a : g->inputs())
        if (a.idx > 0) out.insert(a.idx);
    for (Arg a : g->outputs())
        if (a.idx > 0) out.insert(a.idx);
    for (const Ptr<LayerInfo>& op : g->prog()) {
        if (!op)
            continue;
        if (collectAllInputs) {
            for (Arg a : op->inputs)
                if (a.idx > 0) out.insert(a.idx);
            for (Arg a : op->outputs)
                if (a.idx > 0) out.insert(a.idx);
        }
        if (const vector<Ptr<Graph> >* subs = op->subgraphs()) {
            for (const Ptr<Graph>& sub : *subs)
                collectProtectedArgs(sub, out, true);
        }
    }
}

void eliminateIdentityOpsInGraph(Net::Impl& net, const Ptr<Graph>& graph,
                                 const std::set<int>& protectedArgs)
{
    if (!graph)
        return;
    const vector<Ptr<LayerInfo> >& prog = graph->prog();
    if (prog.empty())
        return;

    const size_t nargs = net.args.size();
    vector<int> argType(nargs, -1);
    for (size_t i = 0; i < nargs; i++)
        argType[i] = net.args[i].type;

    vector<Arg> alias(nargs);
    for (size_t i = 0; i < nargs; i++)
        alias[i] = Arg((int)i);
    auto resolve = [&](Arg a) -> Arg {
        while (a.idx > 0 && (size_t)a.idx < alias.size() && alias[a.idx].idx != a.idx)
            a = alias[a.idx];
        return a;
    };

    vector<Ptr<LayerInfo> > newprog;
    newprog.reserve(prog.size());
    bool changed = false;

    for (const Ptr<LayerInfo>& op : prog) {
        if (!op)
            continue;
        if (vector<Ptr<Graph> >* subs = op->subgraphs()) {
            for (Ptr<Graph>& sub : *subs)
                eliminateIdentityOpsInGraph(net, sub, protectedArgs);
        }

        for (Arg& inp : op->inputs) {
            if (inp.idx > 0)
                inp = resolve(inp);
        }

        bool drop = false;
        if (op->outputs.size() == 1 && !op->subgraphs()) {
            const Arg out = op->outputs[0];
            if (out.idx > 0 && (size_t)out.idx < nargs &&
                net.argKind(out) == DNN_ARG_TEMP && !protectedArgs.count(out.idx))
            {
                if (op->type == "Concat2" && op->inputs.size() == 1 &&
                    op->inputs[0].idx > 0 && op->inputs[0].idx != out.idx)
                {
                    alias[out.idx] = op->inputs[0];
                    argType[out.idx] = argType[op->inputs[0].idx];
                    drop = true;
                }
                else if (op->type == "Cast2" && (op->inputs.size() == 1 || op->inputs.size() == 2) &&
                         op->inputs[0].idx > 0 && op->inputs[0].idx != out.idx)
                {
                    const int t0 = argType[op->inputs[0].idx];
                    const int t1 = (op->inputs.size() == 2 && op->inputs[1].idx > 0)
                                   ? argType[op->inputs[1].idx] : -1;
                    const Layer* l = dynamic_cast<const Layer*>(op.get());
                    if (isIdentityCast2(l, t0, t1)) {
                        alias[out.idx] = op->inputs[0];
                        argType[out.idx] = t0;
                        drop = true;
                    }
                }
            }
        }

        if (drop) {
            changed = true;
            continue;
        }

        // Propagate known types forward so later Cast2 ops see their input depth.
        if (!op->outputs.empty() && !op->inputs.empty() && !op->subgraphs()) {
            bool allKnown = true;
            vector<MatType> inTypes(op->inputs.size(), -1);
            for (size_t k = 0; k < op->inputs.size(); k++) {
                const Arg a = op->inputs[k];
                if (a.empty())
                    continue;
                if ((size_t)a.idx >= nargs || argType[a.idx] < 0) {
                    allKnown = false;
                    break;
                }
                inTypes[k] = argType[a.idx];
            }
            if (allKnown) {
                vector<MatType> outTypes, internals;
                try {
                    op->getTypes(inTypes, (int)op->outputs.size(), 0, outTypes, internals);
                    for (size_t k = 0; k < op->outputs.size() && k < outTypes.size(); k++) {
                        const Arg out = op->outputs[k];
                        if (out.idx > 0 && (size_t)out.idx < nargs && outTypes[k] >= 0)
                            argType[out.idx] = outTypes[k];
                    }
                } catch (...) {
                    // Leave unknown on layers that require runtime shape context in getTypes().
                }
            }
        }

        newprog.push_back(op);
    }

    if (changed)
        graph->setProg(newprog);
}

static bool readConstIntVec(const Net::Impl& net, Arg a, vector<int64_t>& out)
{
    if (a.empty() || !net.isConstArg(a))
        return false;
    const Mat& m = net.argTensor(a);
    if (m.empty() || !m.isContinuous())
        return false;
    const size_t n = m.total();
    out.resize(n);
    if (m.type() == CV_64S) {
        const int64_t* p = m.ptr<int64_t>();
        for (size_t i = 0; i < n; i++) out[i] = p[i];
        return true;
    }
    if (m.type() == CV_32S) {
        const int32_t* p = m.ptr<int32_t>();
        for (size_t i = 0; i < n; i++) out[i] = p[i];
        return true;
    }
    return false;
}

static int inferArgRank(const Net::Impl& net, const vector<Ptr<LayerInfo> >& prog,
                        const vector<int>& prod, Arg a, int depth = 0)
{
    if (a.empty() || depth > 32)
        return -1;
    const ArgData& ad = net.argData(a);
    if (ad.shape.dims > 0)
        return ad.shape.dims;
    if (net.isConstArg(a))
        return net.argTensor(a).dims;
    if ((size_t)a.idx >= prod.size() || prod[a.idx] < 0)
        return -1;
    const LayerInfo* op = prog[prod[a.idx]].get();
    if (!op)
        return -1;
    if (const TransposeLayer* tr = dynamic_cast<const TransposeLayer*>(op)) {
        if (!tr->perm.empty())
            return (int)tr->perm.size();
        return op->inputs.empty() ? -1 : inferArgRank(net, prog, prod, op->inputs[0], depth + 1);
    }
    if (dynamic_cast<const Reshape2Layer*>(op)) {
        if (op->inputs.size() >= 2 && net.isConstArg(op->inputs[1]))
            return (int)net.argTensor(op->inputs[1]).total();
        return -1;
    }
    if (op->type == "Gather2" && op->inputs.size() >= 2) {
        const int r0 = inferArgRank(net, prog, prod, op->inputs[0], depth + 1);
        if (r0 <= 0) return -1;
        if (net.isConstArg(op->inputs[1])) {
            const int ri = net.argData(op->inputs[1]).shape.dims >= 0
                           ? net.argData(op->inputs[1]).shape.dims
                           : net.argTensor(op->inputs[1]).dims;
            return r0 + ri - 1;
        }
        return -1;
    }
    if (op->type == "Unsqueeze" && op->inputs.size() >= 2 && net.isConstArg(op->inputs[1])) {
        const int r0 = inferArgRank(net, prog, prod, op->inputs[0], depth + 1);
        return r0 > 0 ? r0 + (int)net.argTensor(op->inputs[1]).total() : -1;
    }
    if (op->type == "Split2" || op->type == "Slice2" || op->type == "Concat2" ||
        op->type == "LayerNormalization2" || op->type == "Cast2" ||
        op->type == "RotaryEmbedding" || dynamic_cast<const ActivationLayer*>(op)) {
        return op->inputs.empty() ? -1 : inferArgRank(net, prog, prod, op->inputs[0], depth + 1);
    }
    if (dynamic_cast<const NaryEltwiseLayer*>(op) && !op->inputs.empty()) {
        int maxr = -1;
        for (Arg in : op->inputs) {
            int r = inferArgRank(net, prog, prod, in, depth + 1);
            if (r < 0) return -1;
            maxr = std::max(maxr, r);
        }
        return maxr;
    }
    return -1;
}

static bool combineConstBiases4D5D(const Mat& b1, const Mat& b2, Mat& out)
{
    if (b1.type() != CV_32F || b2.type() != CV_32F || !b1.isContinuous() || !b2.isContinuous())
        return false;
    if (b1.dims != 4 || b2.dims != 5 || b2.size[0] != 1)
        return false;
    int d1[4], d2[4], od[4];
    size_t total = 1;
    for (int k = 0; k < 4; ++k) {
        d1[k] = b1.size[k];
        d2[k] = b2.size[k + 1];
        if (d1[k] != d2[k] && d1[k] != 1 && d2[k] != 1)
            return false;
        od[k] = std::max(d1[k], d2[k]);
        total *= (size_t)od[k];
    }
    if (total == 0 || total > (16u << 20))
        return false;
    out.create(4, od, CV_32F);
    const float* p1 = b1.ptr<float>();
    const float* p2 = b2.ptr<float>();
    float* po = out.ptr<float>();
    size_t s1[4], s2[4];
    size_t r1 = 1, r2 = 1;
    for (int k = 3; k >= 0; --k) {
        s1[k] = (d1[k] == 1) ? 0 : r1; r1 *= (size_t)d1[k];
        s2[k] = (d2[k] == 1) ? 0 : r2; r2 *= (size_t)d2[k];
    }
    size_t idx = 0;
    for (int i0 = 0; i0 < od[0]; ++i0)
        for (int i1 = 0; i1 < od[1]; ++i1)
            for (int i2 = 0; i2 < od[2]; ++i2) {
                const float* q1 = p1 + i0 * s1[0] + i1 * s1[1] + i2 * s1[2];
                const float* q2 = p2 + i0 * s2[0] + i1 * s2[1] + i2 * s2[2];
                for (int i3 = 0; i3 < od[3]; ++i3)
                    po[idx++] = q1[i3 * s1[3]] + q2[i3 * s2[3]];
            }
    return true;
}

void fuseGeneralSDPAInGraph(Net::Impl& net, const Ptr<Graph>& graph,
                            const std::set<int>& protectedArgs)
{
    if (!graph)
        return;
    const vector<Ptr<LayerInfo> >& prog = graph->prog();
    const size_t nops = prog.size();
    if (nops < 3)
        return;

    for (const Ptr<LayerInfo>& op : prog) {
        if (!op) continue;
        if (vector<Ptr<Graph> >* subs = op->subgraphs()) {
            for (Ptr<Graph>& sub : *subs)
                fuseGeneralSDPAInGraph(net, sub, protectedArgs);
        }
    }

    const int nargs = (int)net.args.size();
    vector<int> usecounts;
    net.useCounts(usecounts);
    vector<int> prod, firstCons;
    producerOf(prog, nargs, prod);
    firstConsumerOf(prog, nargs, firstCons);

    auto singleUseInternal = [&](Arg a) -> bool {
        return a.idx > 0 && a.idx < nargs && usecounts[a.idx] == 1 && !protectedArgs.count(a.idx);
    };

    vector<bool> dropped(nops, false);
    vector<Ptr<LayerInfo> > replaced(nops);
    int nfused = 0;

    for (size_t s = 0; s < nops; ++s) {
        if (dropped[s] || !prog[s])
            continue;
        float sm_scale = 1.f;
        const Layer* smLayer = dynamic_cast<const Layer*>(prog[s].get());
        if (!smLayer || !getLastAxisSoftmaxInfo(smLayer, sm_scale))
            continue;
        if (prog[s]->inputs.size() != 1 || prog[s]->outputs.size() != 1)
            continue;

        const Arg sm_in = prog[s]->inputs[0];
        const Arg sm_out = prog[s]->outputs[0];
        if (!singleUseInternal(sm_in) || !singleUseInternal(sm_out))
            continue;

        // Forward: Softmax -> MatMul(probs, V)
        const int av_idx = firstCons[sm_out.idx];
        if (av_idx <= (int)s || av_idx >= (int)nops || dropped[av_idx] || !prog[av_idx])
            continue;
        bool av_ta = false, av_tb = false;
        float av_alpha = 1.f;
        const Layer* avLayer = dynamic_cast<const Layer*>(prog[av_idx].get());
        if (!avLayer || !getSimpleMatMulInfo(avLayer, av_ta, av_tb, av_alpha))
            continue;
        if (av_ta || av_tb || av_alpha != 1.f)
            continue;
        if (prog[av_idx]->inputs[0].idx != sm_out.idx)
            continue;
        const Arg V_arg = prog[av_idx]->inputs[1];

        // Backward from sm_in: [Add(bias)] or [Add(b1)->Reshape5->Add(b2)->Reshape4] <- MatMul(Q, K)
        vector<int> mid_ops;
        int qk_idx = -1;
        Arg bias_arg;
        Mat combined_bias;

        const int p0 = prod[sm_in.idx];
        if (p0 < 0 || dropped[p0] || !prog[p0])
            continue;

        auto isAddOp = [](const LayerInfo* op) -> bool {
            const NaryEltwiseLayer* elt = dynamic_cast<const NaryEltwiseLayer*>(op);
            return elt && (elt->op == NaryEltwiseLayer::OPERATION::ADD ||
                           elt->op == NaryEltwiseLayer::OPERATION::SUM) &&
                   op->inputs.size() == 2;
        };

        bool qk_ta = false, qk_tb = false;
        float qk_alpha = 1.f;
        const Layer* p0Layer = dynamic_cast<const Layer*>(prog[p0].get());
        if (p0Layer && getSimpleMatMulInfo(p0Layer, qk_ta, qk_tb, qk_alpha)) {
            qk_idx = p0;
        } else if (isAddOp(prog[p0].get())) {
            for (int side = 0; side < 2; ++side) {
                Arg cand = prog[p0]->inputs[side];
                if (!singleUseInternal(cand))
                    continue;
                const int pk = prod[cand.idx];
                if (pk < 0 || dropped[pk] || !prog[pk])
                    continue;
                const Layer* pkLayer = dynamic_cast<const Layer*>(prog[pk].get());
                if (pkLayer && getSimpleMatMulInfo(pkLayer, qk_ta, qk_tb, qk_alpha)) {
                    qk_idx = pk;
                    bias_arg = prog[p0]->inputs[1 - side];
                    mid_ops.push_back(p0);
                    break;
                }
            }
        } else if (dynamic_cast<const Reshape2Layer*>(prog[p0].get()) && prog[p0]->inputs.size() == 2) {
            // Swin-T shifted-window: MatMul -> Add(const_b1) -> Reshape(1,B,H,S,S) -> Add(const_b2) -> Reshape(B,H,S,S)
            vector<int64_t> s4, s5;
            const Arg r17_in = prog[p0]->inputs[0];
            if (readConstIntVec(net, prog[p0]->inputs[1], s4) && s4.size() == 4 && singleUseInternal(r17_in)) {
                const int p_add2 = prod[r17_in.idx];
                if (p_add2 >= 0 && !dropped[p_add2] && prog[p_add2] && isAddOp(prog[p_add2].get())) {
                    for (int s2 = 0; s2 < 2 && qk_idx < 0; ++s2) {
                        Arg b2_arg = prog[p_add2]->inputs[1 - s2];
                        Arg r16_out = prog[p_add2]->inputs[s2];
                        if (!net.isConstArg(b2_arg) || !singleUseInternal(r16_out))
                            continue;
                        const int p_r16 = prod[r16_out.idx];
                        if (p_r16 < 0 || dropped[p_r16] || !prog[p_r16] ||
                            !dynamic_cast<const Reshape2Layer*>(prog[p_r16].get()) ||
                            prog[p_r16]->inputs.size() != 2)
                            continue;
                        if (!readConstIntVec(net, prog[p_r16]->inputs[1], s5) || s5.size() != 5 || s5[0] != 1)
                            continue;
                        bool shape_inv = (s4[1] == s5[2] && s4[2] == s5[3] && s4[3] == s5[4] &&
                                          (s4[0] == s5[1] || s4[0] == -1));
                        const Arg add1_out = prog[p_r16]->inputs[0];
                        if (!shape_inv || !singleUseInternal(add1_out))
                            continue;
                        const int p_add1 = prod[add1_out.idx];
                        if (p_add1 < 0 || dropped[p_add1] || !prog[p_add1] || !isAddOp(prog[p_add1].get()))
                            continue;
                        for (int s1 = 0; s1 < 2; ++s1) {
                            Arg b1_arg = prog[p_add1]->inputs[1 - s1];
                            Arg qk_out = prog[p_add1]->inputs[s1];
                            if (!net.isConstArg(b1_arg) || !singleUseInternal(qk_out))
                                continue;
                            const int pk = prod[qk_out.idx];
                            if (pk < 0 || dropped[pk] || !prog[pk])
                                continue;
                            const Layer* pkLayer = dynamic_cast<const Layer*>(prog[pk].get());
                            if (pkLayer && getSimpleMatMulInfo(pkLayer, qk_ta, qk_tb, qk_alpha) &&
                                combineConstBiases4D5D(net.argTensor(b1_arg), net.argTensor(b2_arg), combined_bias))
                            {
                                qk_idx = pk;
                                mid_ops = { p_add1, p_r16, p_add2, p0 };
                                break;
                            }
                        }
                    }
                }
            }
        }

        if (qk_idx < 0 || qk_ta)
            continue;
        const bool has_bias = !bias_arg.empty() || !combined_bias.empty();
        if (has_bias && sm_scale != 1.f)
            continue;
        const float eff_scale = has_bias ? qk_alpha : (qk_alpha * sm_scale);
        if (!(eff_scale > 0.f && std::isfinite(eff_scale)))
            continue;

        const Arg Q_arg = prog[qk_idx]->inputs[0];
        const Arg K_arg = prog[qk_idx]->inputs[1];
        if (inferArgRank(net, prog, prod, Q_arg) != 4 ||
            inferArgRank(net, prog, prod, K_arg) != 4 ||
            inferArgRank(net, prog, prod, V_arg) != 4)
            continue;
        if (!bias_arg.empty()) {
            const int br = inferArgRank(net, prog, prod, bias_arg);
            if (br < 1 || br > 4)
                continue;
            const int bt = net.argData(bias_arg).type;
            if (bt >= 0 && bt != CV_32F)
                continue;
        }

        // Check known 4D shapes don't disagree on (B, H)
        const MatShape& qs = net.argData(Q_arg).shape;
        const MatShape& ks = net.argData(K_arg).shape;
        const MatShape& vs = net.argData(V_arg).shape;
        if (qs.dims == 4 && ks.dims == 4 && (qs[0] != ks[0] || qs[1] != ks[1]))
            continue;
        if (qs.dims == 4 && vs.dims == 4 && (qs[0] != vs[0] || qs[1] != vs[1]))
            continue;

        // Optional trailing Transpose([0,2,1,3] -> layout 2, or [2,0,1,3] -> layout 3)
        int tr_idx = -1;
        int out_layout = 1; // [B, H, Sq, Dv]
        const Arg av_out = prog[av_idx]->outputs[0];
        if (singleUseInternal(av_out)) {
            const int c = firstCons[av_out.idx];
            if (c > av_idx && c < (int)nops && !dropped[c] && prog[c]) {
                if (const TransposeLayer* tr = dynamic_cast<const TransposeLayer*>(prog[c].get())) {
                    if (tr->perm.size() == 4) {
                        if (tr->perm[0] == 0 && tr->perm[1] == 2 && tr->perm[2] == 1 && tr->perm[3] == 3) {
                            tr_idx = c;
                            out_layout = 2; // [B, Sq, H, Dv]
                        } else if (tr->perm[0] == 2 && tr->perm[1] == 0 && tr->perm[2] == 1 && tr->perm[3] == 3) {
                            tr_idx = c;
                            out_layout = 3; // [Sq, B, H, Dv]
                        }
                    }
                }
            }
        }

        // If K arrived as K^T via a single-use Transpose([0,2,3,1]), rewrite it to [0,2,1,3]
        // and run SDPA with k_transposed=false so FlashAttention skips the K_buf permute entirely.
        bool k_transposed = !qk_tb;
        if (k_transposed && singleUseInternal(K_arg)) {
            const int kt_idx = prod[K_arg.idx];
            if (kt_idx >= 0 && kt_idx < qk_idx && !dropped[kt_idx] && !replaced[kt_idx] && prog[kt_idx]) {
                if (const TransposeLayer* ktr = dynamic_cast<const TransposeLayer*>(prog[kt_idx].get())) {
                    if (ktr->perm.size() == 4 &&
                        ktr->perm[0] == 0 && ktr->perm[1] == 2 && ktr->perm[2] == 3 && ktr->perm[3] == 1)
                    {
                        LayerParams tp;
                        tp.name = prog[kt_idx]->name;
                        tp.type = "Transpose";
                        int newPerm[4] = { 0, 2, 1, 3 };
                        tp.set("perm", DictValue::arrayInt(newPerm, 4));
                        Ptr<LayerInfo> newTr = LayerFactory::createLayerInstance("Transpose", tp);
                        if (newTr) {
                            newTr->inputs = prog[kt_idx]->inputs;
                            newTr->outputs = prog[kt_idx]->outputs;
                            newTr->netimpl = &net;
                            replaced[kt_idx] = newTr;
                            k_transposed = false;
                        }
                    }
                }
            }
        }

        const int insert_pos = (tr_idx >= 0) ? tr_idx : av_idx;
        if (!combined_bias.empty()) {
            std::string bname = prog[s]->name + "_sdpa_bias";
            while (net.haveArg(bname))
                bname += "_";
            bias_arg = net.newConstArg(bname, combined_bias);
        }

        LayerParams sp;
        sp.name = prog[s]->name + "_sdpa";
        sp.type = "SDPA";
        sp.set("scale", 1.0f / eff_scale);
        sp.set("k_transposed", k_transposed);
        sp.set("output_layout", out_layout);

        Ptr<LayerInfo> sdpa = LayerFactory::createLayerInstance("SDPA", sp);
        if (!sdpa)
            continue;
        sdpa->inputs = { Q_arg, K_arg, V_arg };
        if (!bias_arg.empty())
            sdpa->inputs.push_back(bias_arg);
        sdpa->outputs = prog[insert_pos]->outputs;
        sdpa->netimpl = &net;

        dropped[qk_idx] = true;
        for (int m : mid_ops) dropped[m] = true;
        dropped[s] = true;
        dropped[av_idx] = true;
        if (tr_idx >= 0) dropped[tr_idx] = true;
        dropped[insert_pos] = false;
        replaced[insert_pos] = sdpa;
        nfused++;
    }

    if (nfused > 0) {
        vector<Ptr<LayerInfo> > newprog;
        newprog.reserve(nops);
        for (size_t i = 0; i < nops; ++i) {
            if (replaced[i])
                newprog.push_back(replaced[i]);
            else if (!dropped[i] && prog[i])
                newprog.push_back(prog[i]);
        }
        graph->setProg(newprog);
        CV_LOG_DEBUG(NULL, cv::format("fuseGeneralSDPA: fused %d SDPA block(s) in graph '%s'",
                                      nfused, graph->name().c_str()));
    }
}

void Net::Impl::fuseChains()
{
    if (!mainGraph)
        return;

    // First: it deletes a layer, and if the chain pass absorbed the BatchNorm backwards into
    // the preceding conv it would find nothing left.
    fuseBN();

    std::set<int> protectedArgs;
    for (const Ptr<Graph>& g : allgraphs)
        collectProtectedArgs(g, protectedArgs, false);
    eliminateIdentityOpsInGraph(*this, mainGraph, protectedArgs);

    // Order is load-bearing: each pass matches shapes the one before it leaves.
    // RMSNorm first: the chain pass below would otherwise absorb either of its
    // Muls into a neighbouring chain and leave the pattern unmatchable.
    fuseRMSNorm();
    fuseAttention();
    fuseSliceToSplit();
    fuseMatMulConstBToGemm();
    fuseSharedInputGemm();
    fuseReshapeTranspose();
    fuseInputScalars();
    fuseTransposeMatMul();

    // A sink runs the math it absorbs in its own CPU kernel. setPreferableTarget resolves
    // only CPU and CUDA while mainGraph is set, so nothing reaches here on OpenCL today.
    if (!IS_DNN_OPENCL_TARGET(preferableTarget)) {
        // Only a one-step chain carries the layer's kernel, so absorbing a step can
        // expose a fusable next one.
        vector<int> usecounts;
        for (int iter = 0; iter < 10; iter++) {
            useCounts(usecounts);
            if (!fuseChainsInGraph(*this, mainGraph, usecounts, false))
                break;
        }
    }

    // Leaves a whole layer behind rather than handing math to a sink, so unlike the
    // chain pass it is not restricted to the CPU path.
    fuseInstanceNormAffine();
    fuseGeneralSDPAInGraph(*this, mainGraph, protectedArgs);
}

void Net::Impl::fusePostShapeFold()
{
    if (!mainGraph)
        return;
    std::set<int> protectedArgs;
    for (const Ptr<Graph>& g : allgraphs)
        collectProtectedArgs(g, protectedArgs, false);
    eliminateIdentityOpsInGraph(*this, mainGraph, protectedArgs);
    fuseInputScalars();
    fuseTransposeMatMul();
    fuseGeneralSDPAInGraph(*this, mainGraph, protectedArgs);
}

void Net::Impl::fuseTransformLayoutChains()
{
    // Chain pass only: the passes above already ran before the snapshot. TransformLayout
    // absorbs a single Add, so there is no next step to expose and one round is enough.
    if (!mainGraph || IS_DNN_OPENCL_TARGET(preferableTarget))
        return;
    vector<int> usecounts;
    useCounts(usecounts);
    fuseChainsInGraph(*this, mainGraph, usecounts, true);
}

CV__DNN_INLINE_NS_END
}} // namespace cv::dnn
