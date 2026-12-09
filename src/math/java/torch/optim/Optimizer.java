package torch.optim;

/** Updates parameters from their gradients, one training step at a time. */
public interface Optimizer {

    /**
     * Updates every parameter using its current gradient. Parameters with no gradient are
     * skipped.
     */
    void step();

    /** Clears every parameter's gradient. */
    void zeroGrad();
}
