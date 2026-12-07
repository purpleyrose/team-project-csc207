package trainer;

/**
 * One training batch: {@code batchSize} windows of token IDs laid end to end,
 * and the token that follows each one.
 *
 * <p>{@code targets[i]} is the token that comes right after {@code inputs[i]}
 * in the text, so a model is trained to predict each target from its input.</p>
 *
 * @param inputs  the input token IDs, {@code batchSize * contextLength} of them
 * @param targets the next token after each input, the same length
 */
public record Batch(int[] inputs, int[] targets) {

    /**
     * Creates a batch, copying both arrays so the batch cannot change later.
     *
     * @throws IllegalArgumentException if the arrays differ in length
     */
    public Batch {
        if (inputs.length != targets.length) {
            throw new IllegalArgumentException("A batch needs as many targets as inputs, got "
                    + inputs.length + " inputs and " + targets.length + " targets");
        }
        inputs = inputs.clone();
        targets = targets.clone();
    }

    /**
     * Returns a copy of the input token IDs.
     *
     * @return the inputs
     */
    @Override
    public int[] inputs() {
        return inputs.clone();
    }

    /**
     * Returns a copy of the target token IDs.
     *
     * @return the targets
     */
    @Override
    public int[] targets() {
        return targets.clone();
    }
}
