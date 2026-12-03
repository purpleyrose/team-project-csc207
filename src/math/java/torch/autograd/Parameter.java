package torch.autograd;

import torch.Tensor;

/**
 * A learnable weight that an optimizer can update.
 *
 * <p>{@link Variable}s never change, so a parameter holds the current one and
 * swaps in a fresh one when its value is updated. Models use {@link #get()} in
 * their forward pass; after {@code loss.backward()}, {@link #grad()} holds the
 * gradient for that pass.</p>
 */
public final class Parameter {

    /** The current value, as a leaf of the computation graph. */
    private Variable current;

    /**
     * Creates a parameter.
     *
     * @param initial the starting value
     */
    public Parameter(Tensor initial) {
        set(initial);
    }

    /**
     * Returns the current value for use in a forward pass.
     *
     * @return the current variable
     */
    public Variable get() {
        return current;
    }

    /**
     * Returns the current value as a plain tensor.
     *
     * @return the value
     */
    public Tensor value() {
        return current.data();
    }

    /**
     * Returns the gradient from the last backward pass through {@link #get()}.
     *
     * @return the gradient, or {@code null} if none has been computed
     */
    public Tensor grad() {
        return current.grad();
    }

    /**
     * Replaces the value. The new value has no gradient yet.
     *
     * @param value the new value
     * @throws IllegalArgumentException if {@code value} is null
     */
    public void set(Tensor value) {
        if (value == null) {
            throw new IllegalArgumentException("A parameter's value must not be null");
        }
        current = Variable.parameter(value);
    }

    /** Clears the gradient. */
    public void zeroGrad() {
        current.zeroGrad();
    }
}
