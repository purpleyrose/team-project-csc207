package model;

import java.util.LinkedHashMap;
import java.util.Map;
import java.util.Random;
import torch.FastTensorFactory;
import torch.TensorFactory;
import torch.autograd.Parameter;
import torch.autograd.Variable;

/**
 * A fully connected linear layer that applies a learned weight matrix and an optional bias.
 *
 * <p>The weight has shape {@code [inFeatures, outFeatures]}; when present, the bias has shape
 * {@code [outFeatures]}.</p>
 */
public final class Linear {
    /** Factory used to create parameter tensors. */
    private static final TensorFactory FACTORY = new FastTensorFactory();
    /** Standard deviation of the initial Gaussian weight values. */
    private static final float INIT_STD = 0.02f;

    /** Prefix used for this layer's named parameters. */
    private final String name;
    /** Weight matrix initialized with small Gaussian random values. */
    private final Parameter weight;
    /** Optional bias vector, or {@code null} when this layer has no bias. */
    private final Parameter bias;

    /**
     * Creates a linear layer with Gaussian-initialized weights and an optional zero-initialized
     * bias.
     *
     * @param name        prefix used for the names returned by {@link #namedParameters()}
     * @param inFeatures  number of input features
     * @param outFeatures number of output features
     * @param hasBias     whether to create a bias vector
     * @param random      source of randomness for weight initialization
     */
    public Linear(String name, int inFeatures, int outFeatures, boolean hasBias, Random random) {
        float[] weights = new float[inFeatures * outFeatures];
        for (int i = 0; i < weights.length; i++) {
            weights[i] = (float) (random.nextGaussian() * INIT_STD);
        }

        this.weight = new Parameter(FACTORY.create(weights, new int[] {inFeatures, outFeatures}));
        this.bias = hasBias ? new Parameter(FACTORY.zeros(outFeatures)) : null;
        this.name = name;
    }

    /**
     * Applies the layer to a rank-two batch of input features.
     *
     * @param x input variable of shape {@code [batchSize, inFeatures]}
     * @return output variable of shape {@code [batchSize, outFeatures]}
     */
    public Variable forward(Variable x) {
        Variable y = x.matmul(weight.get());
        if (bias != null) {
            y = y.add(bias.get());
        }
        return y;
    }

    /**
     * Returns the trainable parameters keyed by their layer-qualified names.
     *
     * <p>The weight is always included as {@code name + ".weight"}; the bias is included as
     * {@code name + ".bias"} only when this layer has one. Entries are returned in that order.</p>
     *
     * @return this layer's parameters in insertion order
     */
    public Map<String, Parameter> namedParameters() {
        Map<String, Parameter> params = new LinkedHashMap<>();
        params.put(name + ".weight", weight);
        if (bias != null) {
            params.put(name + ".bias", bias);
        }
        return params;
    }
}
