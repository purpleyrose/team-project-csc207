package model;

import java.util.LinkedHashMap;
import java.util.Map;
import java.util.Random;
import torch.FastTensorFactory;
import torch.TensorFactory;
import torch.autograd.Parameter;
import torch.autograd.Variable;

/**
 * Multi-head causal self-attention: each token builds its output from the tokens
 * at or before its own position, never from later ones.
 *
 * <p>Every token makes a query, a key and a value. A token scores its query against
 * the keys of the tokens it may see, turns the scores into weights with softmax, and
 * takes the weighted mix of their values. The work is split across several heads
 * that each see a slice of the columns, and an output layer combines their results.</p>
 *
 * <p>The weights are named {@code <name>.q}, {@code <name>.k}, {@code <name>.v} and
 * {@code <name>.out}, each with a {@code .weight} and a {@code .bias}, as in the
 * weight-format spec.</p>
 */
public final class CausalSelfAttention {

    /** Creates the mask tensor. */
    private static final TensorFactory FACTORY = new FastTensorFactory();
    /**
     * Added to the score of every future position. After softmax it becomes exactly 0.
     * It is finite rather than negative infinity so softmax cannot produce NaN.
     */
    private static final float MASKED = -1e9f;

    /** Number of heads. */
    private final int numHeads;
    /** Number of columns each head works on: {@code modelDim / numHeads}. */
    private final int headSize;
    /** Makes each token's query. */
    private final Linear queryProj;
    /** Makes each token's key. */
    private final Linear keyProj;
    /** Makes each token's value. */
    private final Linear valueProj;
    /** Combines the heads' results. */
    private final Linear out;

    /**
     * Creates an attention layer with small random weights.
     *
     * @param name   prefix for the weight names, for example {@code "blocks.0.attn"}
     * @param modelDim number of columns in each token's row
     * @param numHeads number of heads; must divide {@code modelDim}
     * @param random shared across the whole model, so the same seed always builds the same weights
     * @throws IllegalArgumentException if {@code numHeads} is not positive or does not divide
     *                                  {@code modelDim}
     */
    public CausalSelfAttention(String name, int modelDim, int numHeads, Random random) {
        if (numHeads <= 0 || modelDim % numHeads != 0) {
            throw new IllegalArgumentException("d_model (" + modelDim
                    + ") must be divisible by n_heads (" + numHeads + ")");
        }
        this.numHeads = numHeads;
        this.headSize = modelDim / numHeads;
        this.queryProj = new Linear(name + ".q", modelDim, modelDim, true, random);
        this.keyProj = new Linear(name + ".k", modelDim, modelDim, true, random);
        this.valueProj = new Linear(name + ".v", modelDim, modelDim, true, random);
        this.out = new Linear(name + ".out", modelDim, modelDim, true, random);
    }

    /**
     * Applies attention to a sequence of tokens.
     *
     * @param x one row per token, shape {@code [seqLen, modelDim]}
     * @return one row per token, shape {@code [seqLen, modelDim]}; row {@code i} depends
     *         only on rows {@code 0} to {@code i} of {@code x}
     */
    public Variable forward(Variable x) {
        int seqLen = x.shape()[0];
        Variable queries = queryProj.forward(x);
        Variable keys = keyProj.forward(x);
        Variable values = valueProj.forward(x);
        Variable mask = causalMask(seqLen);

        Variable[] heads = new Variable[numHeads];
        for (int h = 0; h < numHeads; h++) {
            heads[h] = attendOneHead(queries, keys, values, h, mask);
        }
        return out.forward(Variable.concat(1, heads));
    }

    /**
     * Runs one head: score every pair of tokens, hide the future, turn the scores
     * into weights, and mix the values with those weights.
     *
     * @param queries all heads' queries, shape {@code [seqLen, modelDim]}
     * @param keys    all heads' keys, shape {@code [seqLen, modelDim]}
     * @param values  all heads' values, shape {@code [seqLen, modelDim]}
     * @param head    which head, from {@code 0} to {@code numHeads - 1}
     * @param mask    the causal mask from {@link #causalMask(int)}
     * @return this head's result, shape {@code [seqLen, headSize]}
     */
    private Variable attendOneHead(Variable queries, Variable keys, Variable values,
                                   int head, Variable mask) {
        int start = head * headSize;
        int end = start + headSize;
        Variable qh = queries.slice(1, start, end);
        Variable kh = keys.slice(1, start, end);
        Variable vh = values.slice(1, start, end);

        // scores[i][j]: how well token i's query matches token j's key.
        Variable scores = qh.matmul(kh.transpose(0, 1))
                .mul(1f / (float) Math.sqrt(headSize))
                .add(mask);
        // Each row becomes weights that add up to 1; future positions get 0.
        Variable weights = scores.softmax(1);
        return weights.matmul(vh);
    }

    /**
     * Builds the causal mask: {@code 0} where token {@code i} may look at token
     * {@code j} (that is, {@code j <= i}) and {@link #MASKED} where {@code j > i}.
     *
     * @param seqLen number of tokens
     * @return a constant of shape {@code [seqLen, seqLen]}
     */
    static Variable causalMask(int seqLen) {
        float[] data = new float[seqLen * seqLen];
        for (int i = 0; i < seqLen; i++) {
            for (int j = i + 1; j < seqLen; j++) {
                data[i * seqLen + j] = MASKED;
            }
        }
        return Variable.constant(FACTORY.create(data, new int[] {seqLen, seqLen}));
    }

    /**
     * Returns the learnable weights keyed by their names, in the order q, k, v, out.
     *
     * @return this layer's parameters in a new map
     */
    public Map<String, Parameter> namedParameters() {
        Map<String, Parameter> params = new LinkedHashMap<>();
        params.putAll(queryProj.namedParameters());
        params.putAll(keyProj.namedParameters());
        params.putAll(valueProj.namedParameters());
        params.putAll(out.namedParameters());
        return params;
    }
}