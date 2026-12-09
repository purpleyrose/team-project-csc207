package data_access;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertInstanceOf;

import entities.CharTokenizer;
import entities.DefaultTokenizerFactory;
import entities.Model;
import java.nio.file.Path;
import java.util.Map;
import model.BasicModelConfig;
import model.BigramModel;
import model.DefaultModelFactory;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;
import torch.FastTensorFactory;
import torch.Tensor;

/**
 * Saves and loads real models with the real factories, to check the
 * {@code .tgsw} DAO works with the project's actual entities and not only with stubs.
 */
class TgswRealModelRoundTripTest {

    @TempDir
    Path dir;

    private final TgswModelWeightsDataAccessObject dao = new TgswModelWeightsDataAccessObject(
            new DefaultModelFactory(), new DefaultTokenizerFactory(), new FastTensorFactory());

    @Test
    void bigramModelRoundTrips() throws Exception {
        CharTokenizer tokenizer = CharTokenizer.fromText("hello world\n");
        BasicModelConfig config = BasicModelConfig.bigram(tokenizer.tokens().size(), 8)
                .withTrainingInfo(0.01, 300, 2.5, "test corpus");
        BigramModel original = new BigramModel(config, tokenizer, 42);

        String path = dir.resolve("bigram.tgsw").toString();
        dao.save(path, original);
        Model loaded = dao.load(path);

        assertInstanceOf(BigramModel.class, loaded);
        assertEquals("bigram", loaded.config().getArchitecture());
        assertEquals(config.getVocabSize(), loaded.config().getVocabSize());
        assertEquals(config.getContextLength(), loaded.config().getContextLength());
        assertEquals(300, loaded.config().getTrainSteps().getAsInt());
        assertEquals("test corpus", loaded.config().getCorpusName().get());
        assertEquals(tokenizer.tokens(), loaded.tokenizer().tokens());

        Map<String, Tensor> expected = original.parameters();
        Map<String, Tensor> actual = loaded.parameters();
        assertEquals(expected.keySet(), actual.keySet());
        for (String name : expected.keySet()) {
            assertArrayEquals(expected.get(name).shape(), actual.get(name).shape(), name);
            assertArrayEquals(expected.get(name).toArray(), actual.get(name).toArray(), 0f, name);
        }
    }
}
