package trainer;

import java.util.Random;

/**
 * Cuts random training windows out of an encoded text.
 *
 * <p>Each call to {@link #next()} picks {@code batchSize} random starting points.
 * From each it takes {@code contextLength} tokens as inputs, and the same window
 * shifted one token to the right as targets. The same seed always gives the same
 * batches, so a training run can be repeated.</p>
 */
public class BatchSampler {

    /** The whole encoded text. */
    private final int[] data;
    /** Windows per batch. */
    private final int batchSize;
    /** Tokens per window. */
    private final int contextLength;
    /** Picks the starting points. */
    private final Random random;

    /**
     * Creates a sampler.
     *
     * @param data          the encoded text; copied
     * @param batchSize     windows per batch
     * @param contextLength tokens per window
     * @param seed          seed for the random starting points
     * @throws IllegalArgumentException if a size is not positive, or the text is too
     *                                  short for one window plus its last target
     */
    public BatchSampler(int[] data, int batchSize, int contextLength, long seed) {
        if (data == null) {
            throw new IllegalArgumentException("Data must not be null");
        }
        if (batchSize <= 0) {
            throw new IllegalArgumentException("Batch size must be positive, got " + batchSize);
        }
        if (contextLength <= 0) {
            throw new IllegalArgumentException(
                    "Context length must be positive, got " + contextLength);
        }
        if (data.length < contextLength + 1) {
            throw new IllegalArgumentException("Text has " + data.length
                    + " tokens but needs at least " + (contextLength + 1)
                    + " for a context length of " + contextLength);
        }
        this.data = data.clone();
        this.batchSize = batchSize;
        this.contextLength = contextLength;
        this.random = new Random(seed);
    }

    /**
     * Samples the next batch.
     *
     * @return {@code batchSize} windows, flattened into one input and one target array
     */
    public Batch next() {
        int[] inputs = new int[batchSize * contextLength];
        int[] targets = new int[batchSize * contextLength];
        int startCount = data.length - contextLength;
        for (int b = 0; b < batchSize; b++) {
            int start = random.nextInt(startCount);
            System.arraycopy(data, start, inputs, b * contextLength, contextLength);
            System.arraycopy(data, start + 1, targets, b * contextLength, contextLength);
        }
        return new Batch(inputs, targets);
    }

    /**
     * Returns the number of tokens in each window.
     *
     * @return the context length
     */
    public int contextLength() {
        return contextLength;
    }
}
