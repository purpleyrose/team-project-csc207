package use_case.generate_text;

import java.util.function.DoubleSupplier;
import torch.Functional;
import torch.Tensor;

/**
 * Samples the next token from a non-empty vector of finite model scores.
 * Divides the scores by the temperature and applies {@link Functional#softmax(Tensor, int)}
 * to obtain one probability per token. Lower temperatures favor higher-scoring
 * tokens, while higher temperatures make the probabilities more uniform.
 */
public class TemperatureTokenSampler implements TokenSampler {
    /** Supplies the draw used to select a token from the cumulative probabilities. */
    private final DoubleSupplier randomDraw;

    /** Creates a sampler that uses {@link Math#random()} for each token draw. */
    public TemperatureTokenSampler() {
        this(Math::random);
    }

    /**
     * Creates a sampler with a caller-supplied source of random draws.
     *
     * @param randomDraw supplies one value in {@code [0, 1)} per sampled token
     */
    TemperatureTokenSampler(DoubleSupplier randomDraw) {
        this.randomDraw = randomDraw;

    }

    /**
     * Samples from the softmax of the temperature-scaled scores. At temperatures
     * below one, the largest score is subtracted before division to avoid positive
     * overflow. One draw selects the token from the cumulative probabilities.
     *
     * @param scores a non-empty vector of finite scores indexed by token ID
     * @param temperature a positive, finite sampling temperature
     * @return the selected token ID
     * @throws GenerationException if the score vector or temperature is invalid
     */
    @Override
    public int sample(Tensor scores, float temperature) throws GenerationException {
        if (!Float.isFinite(temperature) || temperature <= 0f) {
            throw new GenerationException("Choose a finite generation temperature greater than 0.");
        }
        if (scores == null || scores.rank() != 1 || scores.shape()[0] == 0) {
            throw new GenerationException("Expected a non-empty vector of token scores.");
        }
        for (float score : scores.toArray()) {
            if (!Float.isFinite(score)) {
                throw new GenerationException("The model returned non-finite token scores.");
            }
        }

        // Shift before dividing so a small temperature cannot overflow the largest score
        if (temperature < 1f) {
            scores = scores.sub(scores.max(0));
        }
        Tensor probabilities = Functional.softmax(scores.div(temperature), 0);
        return chooseToken(probabilities.toArray());
    }

    /**
     * Selects a token by walking the cumulative probabilities in token ID order.
     * Scales the draw by the actual probability total to account for float rounding.
     *
     * @param probabilities the softmax probabilities indexed by token ID
     * @return the selected token ID
     */
    private int chooseToken(float[] probabilities) {
        double total = 0.0;
        for (float probability : probabilities) {
            total += probability;
        }

        double threshold = randomDraw.getAsDouble() * total;
        double cumulative = 0.0;
        for (int token = 0; token < probabilities.length - 1; token++) {
            cumulative += probabilities[token];
            if (cumulative > threshold) {
                return token;
            }
        }
        return probabilities.length - 1;
    }
}
