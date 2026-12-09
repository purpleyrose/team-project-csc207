package torch.optim;

import java.util.ArrayList;
import java.util.List;
import torch.FastTensorFactory;
import torch.TensorFactory;
import torch.autograd.Parameter;

/**
 * The AdamW optimizer: Adam with decoupled weight decay.
 *
 * <p>For each weight it keeps a running average of the gradient (momentum) and of
 * the squared gradient (how large the gradients usually are). Each step moves the
 * weight by roughly {@code learningRate} in the direction the averages point,
 * so every weight learns at a sensible speed whatever the size of its gradients.
 * Weight decay then shrinks each weight slightly towards zero.</p>
 */
public final class AdamW implements Optimizer {

    /** Creates the updated tensors. */
    private static final TensorFactory FACTORY = new FastTensorFactory();

    /** The parameters being trained. */
    private final List<Parameter> parameters;
    /** Step size. */
    private final float learningRate;
    /** How strongly weights are pulled towards zero each step. */
    private final float weightDecay;
    /** Decay rate of the gradient average. */
    private final float beta1;
    /** Decay rate of the squared-gradient average. */
    private final float beta2;
    /** Avoids dividing by zero. */
    private final float epsilon;
    /** Running average of each parameter's gradient. */
    private final List<float[]> firstMoments = new ArrayList<>();
    /** Running average of each parameter's squared gradient. */
    private final List<float[]> secondMoments = new ArrayList<>();
    /** Number of steps taken, for bias correction. */
    private int steps;

    /**
     * Creates an optimizer with the usual betas (0.9 and 0.999) and epsilon (1e-8).
     *
     * @param parameters   the parameters to train
     * @param learningRate the step size
     * @param weightDecay  the weight decay, 0 for none
     */
    public AdamW(List<Parameter> parameters, float learningRate, float weightDecay) {
        this(parameters, learningRate, weightDecay, 0.9f, 0.999f, 1e-8f);
    }

    /**
     * Creates an optimizer.
     *
     * @param parameters   the parameters to train
     * @param learningRate the step size
     * @param weightDecay  the weight decay, 0 for none
     * @param beta1        decay rate of the gradient average, in [0, 1)
     * @param beta2        decay rate of the squared-gradient average, in [0, 1)
     * @param epsilon      a small positive number to avoid dividing by zero
     * @throws IllegalArgumentException if a setting is out of range
     */
    public AdamW(List<Parameter> parameters, float learningRate, float weightDecay,
                 float beta1, float beta2, float epsilon) {
        if (parameters == null || parameters.isEmpty()) {
            throw new IllegalArgumentException("AdamW needs at least one parameter");
        }
        if (!(learningRate > 0) || !Float.isFinite(learningRate)) {
            throw new IllegalArgumentException(
                    "Learning rate must be positive and finite, got " + learningRate);
        }
        if (!(weightDecay >= 0) || !Float.isFinite(weightDecay)) {
            throw new IllegalArgumentException(
                    "Weight decay must be zero or positive, got " + weightDecay);
        }
        if (!(beta1 >= 0 && beta1 < 1) || !(beta2 >= 0 && beta2 < 1)) {
            throw new IllegalArgumentException(
                    "Betas must be in [0, 1), got " + beta1 + " and " + beta2);
        }
        if (!(epsilon > 0)) {
            throw new IllegalArgumentException("Epsilon must be positive, got " + epsilon);
        }
        this.parameters = List.copyOf(parameters);
        this.learningRate = learningRate;
        this.weightDecay = weightDecay;
        this.beta1 = beta1;
        this.beta2 = beta2;
        this.epsilon = epsilon;
        for (Parameter p : this.parameters) {
            int size = p.value().toArray().length;
            firstMoments.add(new float[size]);
            secondMoments.add(new float[size]);
        }
    }

    @Override
    public void step() {
        steps++;
        double correction1 = 1 - Math.pow(beta1, steps);
        double correction2 = 1 - Math.pow(beta2, steps);
        for (int i = 0; i < parameters.size(); i++) {
            Parameter p = parameters.get(i);
            if (p.grad() == null) {
                continue;
            }
            float[] w = p.value().toArray();
            float[] g = p.grad().toArray();
            float[] m = firstMoments.get(i);
            float[] v = secondMoments.get(i);
            for (int k = 0; k < w.length; k++) {
                m[k] = beta1 * m[k] + (1 - beta1) * g[k];
                v[k] = beta2 * v[k] + (1 - beta2) * g[k] * g[k];
                double correctedM = m[k] / correction1;
                double correctedV = v[k] / correction2;
                w[k] -= (float) (learningRate * weightDecay * w[k]);
                w[k] -= (float) (learningRate * correctedM / (Math.sqrt(correctedV) + epsilon));
            }
            p.set(FACTORY.create(w, p.value().shape()));
        }
    }

    @Override
    public void zeroGrad() {
        for (Parameter p : parameters) {
            p.zeroGrad();
        }
    }
}
