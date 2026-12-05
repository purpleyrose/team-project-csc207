package model;

import torch.FastTensorFactory;
import torch.TensorFactory;
import torch.autograd.Parameter;
import torch.autograd.Variable;

import java.util.LinkedHashMap;
import java.util.Map;
import java.util.Random;

public final class TransformerBlock {
    private static final TensorFactory FACTORY = new FastTensorFactory();

    /** Small number layer norm adds before dividing to prevent division by zero */
    private static final float EPSILON = 1e-5f;

    /** Prefix for this block's weight names, for example {@code "blocks.0"}. */
    private final String name;

    /** Layer norm 1 scale, shape {@code [dModel]}, starts as all 1s. */
    private final Parameter ln1Gamma;
    /** Layer norm 1 shift, shape {@code [dModel]}, starts as all 0s. */
    private final Parameter ln1Beta;

    /** Lets each token look at earlier tokens. */
    private final CausalSelfAttention attention;

    /** Layer norm 2 scale, shape {@code [dModel]}, starts as all 1s. */
    private final Parameter ln2Gamma;
    /** Layer norm 2 shift, shape {@code [dModel]}, starts as all 0s. */
    private final Parameter ln2Beta;

    /** Feed-forward up-projection, {@code dModel → dFf}. */
    private final Linear ffIn;
    /** Feed-forward down-projection, {@code dFf → dModel}. */
    private final Linear ffOut;

    /**
     * Creates a transformer block with layer normalization, causal self-attention,
     * and a feed-forward network.
     *
     * @param name   prefix for this block's weight names, for example {@code "blocks.0"}
     * @param dModel number of columns in each token's row
     * @param nHeads number of attention heads; must be positive and divide {@code dModel}
     * @param dFf    number of columns in the feed-forward network's hidden layer
     * @param random shared across the whole model, so the same seed always builds the same weights
     * @throws IllegalArgumentException if {@code nHeads} is not positive or does not divide {@code dModel}
     */
    public TransformerBlock(String name, int dModel, int nHeads, int dFf, Random random) {
        this.name = name;

        this.ln1Gamma = new Parameter(FACTORY.ones(dModel));
        this.ln1Beta = new Parameter(FACTORY.zeros(dModel));
        this.attention = new CausalSelfAttention(name + ".attn", dModel, nHeads, random);
        this.ln2Gamma = new Parameter(FACTORY.ones(dModel));
        this.ln2Beta = new Parameter(FACTORY.zeros(dModel));
        this.ffIn = new Linear(name + ".ff.in", dModel, dFf, true, random);
        this.ffOut = new Linear(name + ".ff.out", dFf, dModel, true, random);
    }

    /**
     * Runs the block: attention with a residual connection, then the feed-forward
     * network with a residual connection, each after a layer norm.
     *
     * @param x one row per token, shape {@code [seqLen, dModel]}
     * @return the updated rows, shape {@code [seqLen, dModel]}
     */
    public Variable forward(Variable x) {
        Variable normed1 = x.layerNorm(ln1Gamma.get(), ln1Beta.get(), EPSILON); // [seqLen, dModel]
        Variable afterAttention = x.add(attention.forward(normed1)); // [seqLen, dModel]
        Variable normed2 = afterAttention.layerNorm(ln2Gamma.get(), ln2Beta.get(), EPSILON); // [seqLen, dModel]
        Variable hidden = ffIn.forward(normed2).gelu(); // [seqLen, dFf]
        return afterAttention.add(ffOut.forward(hidden)); // [seqLen, dModel]
    }

    /**
     * Returns the named parameters of this block, in the spec's order:
     * ln1.gamma, ln1.beta, attention, ln2.gamma, ln2.beta, ffIn, ffOut.
     *
     * @return the named parameters
     */
    public Map<String, Parameter> namedParameters() {
        Map<String, Parameter> params = new LinkedHashMap<>();
        params.put(name + ".ln1.gamma", ln1Gamma);
        params.put(name + ".ln1.beta", ln1Beta);
        params.putAll(attention.namedParameters());
        params.put(name + ".ln2.gamma", ln2Gamma);
        params.put(name + ".ln2.beta", ln2Beta);
        params.putAll(ffIn.namedParameters());
        params.putAll(ffOut.namedParameters());
        return params;
    }
}
