package use_case.generate_text;

import java.util.function.DoubleSupplier;
import torch.Functional;
import torch.Tensor;

public class TemperatureTokenSampler implements TokenSampler {
    private final DoubleSupplier randomDraw;

    public TemperatureTokenSampler() {
        this(Math::random);
    }

    TemperatureTokenSampler(DoubleSupplier randomDraw) {
        this.randomDraw = randomDraw;

    }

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
