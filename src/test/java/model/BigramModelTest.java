package model;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertInstanceOf;
import static org.junit.jupiter.api.Assertions.assertSame;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import entities.CharTokenizer;
import entities.Model;
import java.util.Map;
import java.util.Optional;
import java.util.OptionalDouble;
import java.util.OptionalInt;
import org.junit.jupiter.api.Test;
import torch.FastTensorFactory;
import torch.Tensor;
import torch.TensorFactory;

/** Tests for {@link BigramModel}, {@link BasicModelConfig} and {@link DefaultModelFactory}. */
class BigramModelTest {

    private static final TensorFactory F = new FastTensorFactory();
    private static final CharTokenizer TOK = CharTokenizer.fromText("abc");

    private static BigramModel model() {
        return new BigramModel(BasicModelConfig.bigram(3, 8), TOK, 1);
    }

    @Test
    void forwardGivesOneRowOfScoresPerToken() {
        BigramModel m = model();
        assertArrayEquals(new int[] {4, 3}, m.forward(new int[] {0, 2, 2, 1}).shape());
        // Row i of the output is the table row of token i.
        assertArrayEquals(m.nextTokenScores(2), m.forward(new int[] {2}).data().toArray(), 0f);
    }

    @Test
    void parametersAreOneVocabByVocabTable() {
        Map<String, Tensor> params = model().parameters();
        assertEquals(1, params.size());
        assertArrayEquals(new int[] {3, 3}, params.get(BigramModel.TABLE).shape());
    }

    @Test
    void sameSeedGivesSameStartingWeights() {
        assertArrayEquals(model().parameters().get(BigramModel.TABLE).toArray(),
                model().parameters().get(BigramModel.TABLE).toArray(), 0f);
    }

    @Test
    void loadParametersReplacesTheTable() {
        BigramModel m = model();
        float[] w = {1, 2, 3, 4, 5, 6, 7, 8, 9};
        m.loadParameters(Map.of(BigramModel.TABLE, F.create(w, new int[] {3, 3})));
        assertArrayEquals(new float[] {4, 5, 6}, m.nextTokenScores(1), 0f);
    }

    @Test
    void loadParametersRejectsMissingExtraAndWrongShapedTensors() {
        BigramModel m = model();
        Tensor good = F.create(new float[9], new int[] {3, 3});
        assertEquals("Missing tensor 'embed.token'",
                assertThrows(IllegalArgumentException.class,
                        () -> m.loadParameters(Map.of())).getMessage());
        assertEquals("Unexpected tensor 'foo'",
                assertThrows(IllegalArgumentException.class,
                        () -> m.loadParameters(
                                Map.of(BigramModel.TABLE, good, "foo", good))).getMessage());
        assertEquals("Shape mismatch for 'embed.token': file [2, 3], model [3, 3]",
                assertThrows(IllegalArgumentException.class, () -> m.loadParameters(
                        Map.of(BigramModel.TABLE, F.create(new float[6],
                                new int[] {2, 3})))).getMessage());
    }

    @Test
    void rejectsWrongArchitectureOrVocabulary() {
        BasicModelConfig transformer = new BasicModelConfig("transformer", 3, 8, 4, 1, 1, 8,
                OptionalDouble.empty(), OptionalInt.empty(), OptionalDouble.empty(),
                Optional.empty());
        assertThrows(IllegalArgumentException.class, () -> new BigramModel(transformer, TOK, 0));
        assertThrows(IllegalArgumentException.class,
                () -> new BigramModel(BasicModelConfig.bigram(5, 8), TOK, 0));
    }

    @Test
    void factoryBuildsBigramsAndRejectsUnknownArchitectures() {
        Model m = new DefaultModelFactory().create(BasicModelConfig.bigram(3, 8), TOK, 0);
        assertInstanceOf(BigramModel.class, m);
        assertSame(TOK, m.tokenizer());
        BasicModelConfig lstm = new BasicModelConfig("lstm", 3, 8, 0, 0, 0, 0,
                OptionalDouble.empty(), OptionalInt.empty(), OptionalDouble.empty(),
                Optional.empty());
        assertEquals("Unknown architecture 'lstm'", assertThrows(IllegalArgumentException.class,
                () -> new DefaultModelFactory().create(lstm, TOK, 0)).getMessage());
    }

    @Test
    void configValidatesAndRecordsTrainingInfo() {
        assertThrows(IllegalArgumentException.class, () -> BasicModelConfig.bigram(0, 8));
        assertThrows(IllegalArgumentException.class,
                () -> new BasicModelConfig(" ", 3, 8, 0, 0, 0, 0,
                        OptionalDouble.empty(), OptionalInt.empty(), OptionalDouble.empty(),
                        Optional.empty()));
        assertThrows(IllegalArgumentException.class,
                () -> new BasicModelConfig("transformer", 3, 8, 10, 1, 3, 8,
                        OptionalDouble.empty(), OptionalInt.empty(), OptionalDouble.empty(),
                        Optional.empty()));
        BasicModelConfig c = BasicModelConfig.bigram(3, 8).withTrainingInfo(0.01, 100, 2.5,
                "Shakespeare");
        assertEquals("bigram", c.getArchitecture());
        assertEquals(0, c.getNumLayers());
        assertEquals(100, c.getTrainSteps().getAsInt());
        assertEquals(Optional.of("Shakespeare"), c.getCorpusName());
    }

    /** The factory builds a transformer for a "transformer" config. */
    @Test
    void factoryBuildsTransformers() {
        Model m = new DefaultModelFactory().create(BasicModelConfig.transformer(3, 8, 4, 1, 2, 8),
                TOK, 0);

        assertTrue(m instanceof TransformerModel);
        assertEquals("transformer", m.config().getArchitecture());
    }

    /** A transformer config needs every size to be positive. */
    @Test
    void transformerConfigRejectsZeroSizes() {
        assertThrows(IllegalArgumentException.class,
                () -> BasicModelConfig.transformer(3, 8, 4, 0, 2, 8));
        assertThrows(IllegalArgumentException.class,
                () -> BasicModelConfig.transformer(3, 8, 4, 1, 3, 8));
    }
}