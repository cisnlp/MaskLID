#!/usr/bin/env python3
"""MaskLID on a GPU: many texts at once, with torch. Same output as masklid.py (MaskLID.predict_codeswitch).

With wordNgrams 1 (GlotLID v4) a text's fastText vector is the mean of its words' feature vectors and the end of
line, so every step of MaskLID is array maths on word vectors, done for a whole batch of texts at once: the word
vectors and their label ranks, the masking rounds, and for assign="switch" the word log-probabilities and the
Viterbi pass. Only the per-text bookkeeping is Python.

    pip install fasttext-turbo numpy threadpoolctl GlotScript torch

    from masklid import MASKLID_BALANCED
    from masklid_gpu import GpuMaskLID
    g = GpuMaskLID("model_v4.bin", device="cuda")
    g.predict_codeswitch(texts, **MASKLID_BALANCED)   # list of (languages and their words, tokens, token labels)

Uses all labels of the model (as MaskLID with languages=-1, renormalize=False). tokenizer="fasttext" uses the
model's own tokens instead of masklid.tokenize (a token made only of numbers, punctuation and symbols gets no label).
"""
import numpy as np
import torch
import fasttext

import masklid


class GpuMaskLID:
    def __init__(self, model_path, device="cuda", tokenizer="masklid", batch_size=8192):
        """model_path: path of a fastText model, or a model loaded with fasttext.load_model. tokenizer: "masklid"
        (default, as masklid.py) or "fasttext". batch_size: texts per GPU batch."""
        if tokenizer not in ("masklid", "fasttext"):
            raise ValueError('tokenizer must be "masklid" or "fasttext"')
        self.ml = masklid
        self.model = fasttext.load_model(model_path) if isinstance(model_path, str) else model_path
        self.dev = torch.device(device)
        self.tokenizer = tokenizer
        self.batch_size = batch_size
        self.all_labels = list(self.model.get_labels())
        self.L = len(self.all_labels)
        self.In = torch.from_numpy(np.ascontiguousarray(self.model.get_input_matrix())).to(self.dev)
        self.Out = torch.from_numpy(np.ascontiguousarray(self.model.get_output_matrix())).to(self.dev)
        eos = self.model.get_subwords("</s>")[1]
        self.c_eos = self.In[torch.as_tensor(eos, device=self.dev)].sum(0)
        self.n_eos = float(len(eos))
        self._ids = {}
        self._wscript = {}
        self._script_cand = {}
        self._fitL = {}
        self._neutral = {}

    # ---- words ------------------------------------------------------------------------------------------------
    def _tokens(self, text):
        if self.tokenizer == "masklid":
            return self.ml.tokenize(text)
        toks = [t for t in self.model.get_line(text.replace("\r", " ").replace("\n", " "))[0] if t != "</s>"]
        return list(zip(toks, self._neutral_flags(toks)))

    def _word_vectors(self, uniq):
        ids, offs = [], []
        for w in uniq:
            v = self._ids.get(w)
            if v is None:
                v = self._ids[w] = self.model.get_subwords(w)[1]
            offs.append(len(ids)); ids.extend(v)
        ids_t = torch.as_tensor(np.asarray(ids, dtype=np.int64), device=self.dev)
        offs_t = torch.as_tensor(np.asarray(offs, dtype=np.int64), device=self.dev)
        C = torch.nn.functional.embedding_bag(ids_t, self.In, offs_t, mode="sum")
        n = torch.as_tensor([len(self._ids[w]) for w in uniq], device=self.dev, dtype=torch.float32)
        return C, n

    def _wscript_of(self, w):
        s = self._wscript.get(w)
        if s is None:
            s = self._wscript[w] = self.ml._word_scripts(w)[0][1] if w.strip() else "Zyyy"
        return s

    # ---- batched prediction -------------------------------------------------------------------------------------
    def _predict(self, G, Nw, M):
        """Top label and probability of the words M (bool [B, W]) of every text (softmax over all labels)."""
        Mf = M.float()
        s = torch.einsum("bw,bwd->bd", Mf, G) + self.c_eos
        cnt = (Mf * Nw).sum(1) + self.n_eos
        logits = (s / cnt[:, None]) @ self.Out.T
        p = torch.softmax(logits, 1)
        prob, lab = p.max(1)
        return lab, prob

    def predict_codeswitch(self, texts, beta, alpha, min_prob, min_length, max_lambda=1, max_retry=3,
                           alpha_step_increase=5, beta_step_increase=5, assign="mask", switch_penalty=4.0,
                           min_chars=6, scripts=False):
        """MaskLID.predict_codeswitch(text, ..., return_words=True) for every text of `texts` (same arguments).

        Returns:
            list: for each text, (dict of languages and their words, tokens, label of each token or None).
        """
        if assign not in ("mask", "switch"):
            raise ValueError('assign must be "mask" or "switch"')
        if scripts and self.ml._word_scripts is None:
            raise ImportError("scripts=True needs GlotScript >= 2.1: pip install -U GlotScript")
        out = [None] * len(texts)
        toks = [self._tokens(t) for t in texts]
        words = [[t for t, n in tk if not n] for tk in toks]
        order = sorted(range(len(texts)), key=lambda i: len(words[i]))  # similar lengths per batch: less padding
        for s in range(0, len(order), self.batch_size):
            idx = order[s:s + self.batch_size]
            res = self._batch([words[i] for i in idx], [toks[i] for i in idx], beta, alpha, min_prob, min_length,
                              max_lambda, max_retry, alpha_step_increase, beta_step_increase, assign, switch_penalty,
                              min_chars, scripts)
            for i, r in zip(idx, res):
                out[i] = r
        return out

    @torch.no_grad()
    def _batch(self, words, toks, beta, alpha, min_prob, min_length, max_lambda, max_retry, astep, bstep, assign,
               penalty, min_chars, scripts):
        dev = self.dev
        B = len(words)
        W = max(1, max(len(w) for w in words))
        uniq = sorted({w for ws in words for w in ws})
        uid = {w: i for i, w in enumerate(uniq)}
        depth = max(beta + max_retry * bstep, alpha + max_retry * astep)
        if uniq:
            C, n = self._word_vectors(uniq)
            ranks = []
            for a in range(0, len(uniq), 8192):  # each word's labels ranked by logit (ties in label order), top `depth`
                sc = C[a:a + 8192] @ self.Out.T
                ranks.append(torch.sort(sc, dim=1, descending=True, stable=True).indices[:, :depth].to(torch.int32))
            R = torch.cat(ranks)
        # padded [B, W] arrays of word ids, UTF-8 bytes and characters, from one flat list
        lens = np.fromiter((len(ws) for ws in words), dtype=np.int64, count=B)
        flat = np.fromiter((uid[w] for ws in words for w in ws), dtype=np.int64, count=int(lens.sum()))
        rows = np.repeat(np.arange(B), lens)
        cols = np.arange(len(flat)) - np.repeat(np.cumsum(lens) - lens, lens)
        ubytes = np.fromiter((len(w.encode("utf-8")) for w in uniq), dtype=np.int64, count=len(uniq))
        uchars = np.fromiter((len(w) for w in uniq), dtype=np.int64, count=len(uniq))
        widx = np.full((B, W), -1, dtype=np.int64); widx[rows, cols] = flat
        wbytes = np.zeros((B, W), dtype=np.int64); wbytes[rows, cols] = ubytes[flat]
        self._wchars = np.zeros((B, W), dtype=np.int64); self._wchars[rows, cols] = uchars[flat]
        self._widx = np.where(widx >= 0, widx, 0)
        valid_np = widx >= 0
        has_words = valid_np.any(1)
        results = [None] * B
        if uniq:
            wi = torch.as_tensor(np.where(valid_np, widx, 0), device=dev)
            valid = torch.as_tensor(valid_np, device=dev)
            wb = torch.as_tensor(wbytes, device=dev)
            G = C[wi] * valid[..., None]
            Nw = n[wi] * valid
            Rg = R[wi]                                            # [B, W, depth]
            remaining = valid.clone(); text_m = valid.clone()
            index = torch.zeros(B, dtype=torch.long, device=dev); retry = torch.zeros_like(index)
            be = torch.full((B,), beta, device=dev); al = torch.full((B,), alpha, device=dev)
            done = ~torch.as_tensor(has_words, device=dev)
            steps = []
            while True:
                active = ~done & (index < max_lambda) & (retry < max_retry)
                if not bool(active.any()):
                    break
                lab, _ = self._predict(G, Nw, text_m)
                eq = Rg == lab[:, None, None].to(torch.int32)
                rank = torch.where(eq.any(-1), eq.to(torch.int8).argmax(-1), torch.full_like(index[:, None], depth))
                masked = remaining & (rank < be[:, None])
                newrem = remaining & ~(rank < al[:, None])
                cnt_m = masked.sum(1)
                size_m = (wb * masked).sum(1) + (cnt_m - 1).clamp(min=0)
                cond = (size_m > min_length) | (index == 0)
                tl, tp = self._predict(G, Nw, masked)
                accepted = active & cond & (((tp > min_prob) & (tl == lab)) | (index == 0))
                steps.append((accepted.cpu().numpy(), lab.cpu().numpy(), masked.cpu().numpy()))
                a2 = active[:, None]
                remaining = torch.where(a2, newrem, remaining)
                text_m = torch.where(a2 & accepted[:, None], newrem, text_m)
                rej = active & ~accepted
                index = index + accepted.long(); retry = retry + rej.long()
                be = be + bstep * rej.long(); al = al + astep * rej.long()
                cnt_t = text_m.sum(1)
                size_t = (wb * text_m).sum(1) + (cnt_t - 1).clamp(min=0)
                done = done | (active & (size_t < min_length))
        # MaskLID's result per text
        for b in range(B):
            ws = words[b]
            if not ws:
                results[b] = ({}, [t for t, _ in toks[b]], [None] * len(toks[b]))
                continue
            post, wl = {}, [None] * len(ws)
            for acc, lab, masked in steps:
                if acc[b]:
                    l = self.all_labels[int(lab[b])]
                    ii = np.nonzero(masked[b, :len(ws)])[0]
                    post.setdefault(l, set()).update(int(i) for i in ii)
                    for i in ii:
                        if wl[i] is None:
                            wl[i] = l
            result = {l: " ".join(ws[i] for i in sorted(ii)) for l, ii in post.items()}
            it = iter(wl)
            results[b] = (result, [t for t, _ in toks[b]], [None if nn else next(it) for _, nn in toks[b]])
        if assign == "switch" and uniq:
            results = self._switch(results, words, uid, C, n, penalty, min_chars, scripts)
        return results

    # ---- assign="switch": Viterbi over words, batched ------------------------------------------------------------
    def _svec(self, C, n, ids):
        """fastText sentence vectors of word groups: (sum c_w + c_eos) / (sum n_w + n_eos)."""
        return (C[ids].sum(0) + self.c_eos) / (n[ids].sum() + self.n_eos)

    def _fit_row(self, sc):
        """Labels of the model written in script sc (all labels for Zyyy, Zinh, Zzzz), as a bool row, cached."""
        r = self._fitL.get(sc)
        if r is None:
            r = self._fitL[sc] = (np.ones(self.L, dtype=bool) if sc in ("Zyyy", "Zinh", "Zzzz") else
                                  np.array([self.ml._script_fits(sc, l) for l in self.all_labels]))
        return r

    def _switch(self, results, words, uid, C, n, penalty, min_chars, scripts):
        dev = self.dev
        index = {l: i for i, l in enumerate(self.all_labels)}
        SV = (C + self.c_eos) / (n[:, None] + self.n_eos)                 # each word on its own
        lse = torch.cat([torch.logsumexp(SV[a:a + 65536] @ self.Out.T, 1) for a in range(0, len(SV), 65536)])
        B = len(results)
        W = max(1, max(len(w) for w in words))
        uniq = [None] * len(uid)
        for w, i in uid.items():
            uniq[i] = w
        if scripts:
            wsc = [self._wscript_of(w) for w in uniq]
            sids = {}
            sid = np.array([sids.setdefault(x, len(sids)) for x in wsc], dtype=np.int64)
            FT = torch.as_tensor(np.stack([self._fit_row(x) for x in sids]), device=dev)   # [scripts, labels]
        allowed_l = []
        for b, (result, tokens, _) in enumerate(results):
            ws = words[b]
            if not ws:
                allowed_l.append([0]); continue
            allowed = sorted(index[l] for l in result) if result else list(range(self.L))
            if scripts:
                ids = self._widx[b, :len(ws)].tolist()
                extra = set()
                for sc in sorted({wsc[i] for i in ids} - {"Zyyy", "Zinh", "Zzzz"}):
                    row = self._fit_row(sc)
                    if not row[allowed].any():
                        # no found language is written in this script: predict its words among labels of the script
                        cand = self._script_cand.get(sc)
                        if cand is None:
                            cand = self._script_cand[sc] = torch.as_tensor(np.nonzero(row)[0], device=dev)
                        if len(cand):
                            sel = torch.as_tensor([i for i in ids if wsc[i] == sc], device=dev)
                            s_ = self.Out[cand] @ self._svec(C, n, sel)
                            extra.add(int(cand[int(torch.argmax(s_))]))
                if extra:
                    allowed = sorted(set(allowed) | extra)
            allowed_l.append(allowed)
        K = max(len(a) for a in allowed_l)
        A = np.zeros((B, K), dtype=np.int64); Aok = np.zeros((B, K), dtype=bool)
        for b, a in enumerate(allowed_l):
            A[b, :len(a)] = a; Aok[b, :len(a)] = True
        widx, wc = self._widx, self._wchars
        nw = np.fromiter((len(ws) for ws in words), dtype=np.int64, count=B)
        At = torch.as_tensor(A, device=dev); okt = torch.as_tensor(Aok, device=dev)
        wi = torch.as_tensor(widx, device=dev); nwt = torch.as_tensor(nw, device=dev)
        valid = torch.arange(W, device=dev)[None] < nwt[:, None]
        NEG = torch.tensor(-float("inf"), device=dev)
        # emissions: log-probability of each allowed label for each word on its own
        E = torch.einsum("bwd,bkd->bwk", SV[wi], self.Out[At]) - lse[wi][..., None]
        if scripts:
            S = torch.as_tensor(sid, device=dev)[wi]                          # [B, W] script of each word
            F = FT[S[..., None], At[:, None, :]] & okt[:, None, :]            # labels written in the word's script
            F = torch.where(F.any(-1, keepdim=True), F, okt[:, None, :].expand_as(F))  # none: every allowed label
            E = torch.where(F, E, NEG)
        else:
            E = torch.where(okt[:, None, :], E, NEG)
        score = E[:, 0].clone()
        ar = torch.arange(K, device=dev)[None].expand(B, K)
        backs = []
        for k in range(1, W):
            live = (k < nwt)[:, None]
            best = score.argmax(1)
            switch = score.gather(1, best[:, None]) - penalty
            stay = score >= switch
            back = torch.where(stay, ar, best[:, None].expand(B, K))
            new = torch.where(stay, score, switch) + E[:, k]
            score = torch.where(live, new, score)
            backs.append(torch.where(live, back, ar))
        path = [score.argmax(1)]
        for back in reversed(backs):
            path.append(back.gather(1, path[-1][:, None])[:, 0])
        P = torch.stack(path[::-1], 1)                                        # [B, W] label slot per word
        Pv = torch.where(valid, P, torch.full_like(P, K))                     # padding goes to an extra slot K
        chars = torch.zeros(B, K + 1, dtype=torch.long, device=dev).scatter_add_(1, Pv, torch.as_tensor(wc, device=dev))[:, :K]
        pos = torch.arange(W, device=dev)[None].expand(B, W)
        first = torch.full((B, K + 1), W, dtype=torch.long, device=dev).scatter_reduce_(1, Pv, pos, "amin")[:, :K]
        present = first < W
        keep = present & (chars >= min_chars)
        # no label long enough: the one with most characters (ties: the first in the text)
        key = torch.where(present, chars * (W + 1) - first, torch.full_like(chars, -1))
        fallback = torch.zeros_like(keep).scatter_(1, key.argmax(1, keepdim=True), True)
        keep = torch.where(keep.any(1, keepdim=True), keep, fallback & present)
        if scripts:  # a language that is the only one of its words' script is kept whatever its length
            only = (F.sum(-1) == 1) & valid
            forced = torch.zeros(B, K + 1, dtype=torch.bool, device=dev).scatter_(1, torch.where(only, P, K), True)[:, :K]
            keep = keep | forced
        P = P.cpu().numpy(); keep = keep.cpu().numpy()
        out = []
        for b, (result, tokens, _) in enumerate(results):
            ws = words[b]
            if not ws:
                out.append(({}, tokens, [None] * len(tokens))); continue
            labs = [self.all_labels[i] for i in allowed_l[b]]
            kb = keep[b]
            tl, it = [], iter(P[b, :len(ws)].tolist())
            for nn in self._neutral_flags(tokens):
                if nn:
                    tl.append(None)
                else:
                    k = next(it); tl.append(labs[k] if kb[k] else None)
            res = {}
            for t, x in zip(tokens, tl):
                if x is not None:
                    res.setdefault(x, []).append(t)
            out.append(({l: " ".join(v) for l, v in res.items()}, tokens, tl))
        return out

    def _neutral_flags(self, tokens):
        f = self._neutral
        r = []
        for t in tokens:
            v = f.get(t)
            if v is None:
                v = f[t] = all(self.ml.is_neutral(c) for c in t)
            r.append(v)
        return r
