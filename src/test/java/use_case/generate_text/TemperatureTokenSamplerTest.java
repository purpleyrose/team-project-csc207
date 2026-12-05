package use_case.generate_text;

import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.ValueSource;
import torch.NaiveTensor;
import torch.Tensor;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

/** Tests temperature-based token selection using fixed scores and controlled draws. */
class TemperatureTokenSamplerTest {
    private final TokenSampler sampler = new TemperatureTokenSampler(() -> 0.20);

    private static Tensor scores(float... values) {
        return new NaiveTensor(values, new int[]{values.length});
    }

    @Test
    void changingOnlyTemperatureChangesTheSelectedToken() throws GenerationException {
        Tensor logits = scores(0f, 2f);

        // At temperature 1, token 0 has probability 0.119, below the draw of 0.20.
        assertEquals(1, sampler.sample(logits, 1f));

        // At temperature 2, token 0 has probability 0.269, above the same draw.
        assertEquals(0, sampler.sample(logits, 2f));
    }

    @Test
    void singleTokenVocabularyReturnsTokenZero() throws GenerationException {
        assertEquals(0, sampler.sample(scores(-7f), 1f));
    }

    @Test
    void acceptsTheSmallestPositiveTemperature() throws GenerationException {
        assertEquals(0, sampler.sample(scores(2f, 1f), Float.MIN_VALUE));
    }

    @ParameterizedTest
    @ValueSource(floats = {0f, -1f, Float.NaN, Float.POSITIVE_INFINITY, Float.NEGATIVE_INFINITY})
    void rejectsInvalidTemperature(float temperature) {
        GenerationException error = assertThrows(GenerationException.class,
                () -> sampler.sample(scores(1f), temperature));
        assertTrue(error.getMessage().contains("temperature"));
    }

    @Test
    void rejectsUnusableScores() {
        Tensor matrix = new NaiveTensor(new float[]{1f, 2f}, new int[]{1, 2});
        Tensor[] invalidScores = {
                null,
                scores(),
                matrix,
                scores(Float.NaN),
                scores(Float.POSITIVE_INFINITY),
                scores(Float.NEGATIVE_INFINITY)
        };

        for (Tensor invalid : invalidScores) {
            GenerationException error = assertThrows(GenerationException.class,
                    () -> sampler.sample(invalid, 1f));
            assertTrue(error.getMessage().contains("scores"));
        }
    }

    @Test
    void nearOneDrawSkipsZeroProbabilityToken() throws GenerationException {
        TokenSampler nearOne = new TemperatureTokenSampler(() -> Math.nextDown(1.0));
        assertEquals(1, nearOne.sample(scores(0f, 2f, -1000f), 1f));
    }
}
