package torch.autograd;

import torch.Tensor;

/**
 * A learnable weight that an optimizer can update.
 *
 * <p>{@link Variable}s never change, so a parameter holds the current one and
 * swaps in a fresh one when its value is updated. Models use {@link #get()} in
 * their forward pass; after {@code loss.backward()}, {@link #grad()} holds the
 * gradient for that pass.</p>
 *
 * <p>For training several windows at once, a worker thread can give itself a
 * private leaf with {@link #bindWorkerLeaf()}. While it is bound, {@link #get()}
 * on that thread returns the private leaf, so the thread's backward pass never
 * touches the shared gradient. The trainer then adds each worker's gradient
 * with {@link #addGrad(Tensor)}, in a fixed order.</p>
 */
public final class Parameter {

    /** The current value, as a leaf of the computation graph. */
    private Variable current;
    /** A worker thread's private leaf, while it is bound. */
    private final ThreadLocal<Variable> workerLeaf = new ThreadLocal<>();

    /**
     * Creates a parameter.
     *
     * @param initial the starting value
     */
    public Parameter(Tensor initial) {
        set(initial);
    }

    /**
     * Returns the current value for use in a forward pass: the calling thread's
     * private leaf if it has bound one, otherwise the shared leaf.
     *
     * @return the variable to use
     */
    public Variable get() {
        Variable leaf = workerLeaf.get();
        return leaf != null ? leaf : current;
    }

    /**
     * Gives the calling thread a private leaf holding the current value. Until
     * {@link #unbindWorkerLeaf()}, {@link #get()} on this thread returns it, and its
     * gradient stays separate from every other thread's.
     *
     * @return the private leaf, whose {@code grad()} holds this thread's gradient after backward
     */
    public Variable bindWorkerLeaf() {
        Variable leaf = Variable.parameter(current.data());
        workerLeaf.set(leaf);
        return leaf;
    }

    /**
     * Removes the calling thread's private leaf, so {@link #get()} returns the shared one again.
     */
    public void unbindWorkerLeaf() {
        workerLeaf.remove();
    }

    /**
     * Adds a gradient to the shared leaf's gradient, as a backward pass would.
     *
     * @param gradient a gradient with this parameter's shape
     */
    public void addGrad(Tensor gradient) {
        current.addToGrad(gradient);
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
