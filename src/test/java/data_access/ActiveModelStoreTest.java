package data_access;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertSame;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import entities.CharTokenizer;
import entities.Corpus;
import entities.Model;
import entities.ModelConfig;
import entities.Tokenizer;
import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import model.BasicModelConfig;
import model.DefaultModelFactory;
import model.TransformerModel;
import org.junit.jupiter.api.Test;
import torch.Tensor;
import trainer.LanguageModelTrainer;
import use_case.generate_text.GenerationException;
import use_case.generate_text.ModelGeneration;
import use_case.train_model.TrainModelInputData;

/** Tests for {@link ActiveModelStore} and {@link TrainedModelGeneration}. */
class ActiveModelStoreTest {

    /** The test vocabulary: a, b and c. */
    private static final CharTokenizer TOKENIZER = CharTokenizer.fromText("abc");

    /**
     * Creates a small transformer over a, b and c with a context of 4 tokens.
     *
     * @return the model
     */
    private static TransformerModel smallTransformer() {
        return new TransformerModel(BasicModelConfig.transformer(3, 4, 8, 1, 2, 16), TOKENIZER, 1);
    }

    /**
     * Returns the index of the largest score.
     *
     * @param scores the scores
     * @return the best token ID
     */
    private static int best(Tensor scores) {
        float[] values = scores.toArray();
        int best = 0;
        for (int i = 1; i < values.length; i++) {
            if (values[i] > values[best]) {
                best = i;
            }
        }
        return best;
    }

    /** Before anything is trained, Generate Text finds no model. */
    @Test
    void startsEmpty() {
        ActiveModelStore store = new ActiveModelStore();

        assertTrue(store.getActiveModel().isEmpty());
        assertTrue(store.getModel().isEmpty());
    }

    /** Once a model is set, Generate Text can use it and Save can get it back. */
    @Test
    void holdsTheLastModelSet() {
        ActiveModelStore store = new ActiveModelStore();
        TransformerModel first = smallTransformer();
        TransformerModel second = smallTransformer();

        store.setActiveModel(first);
        store.setActiveModel(second);

        assertTrue(store.getActiveModel().isPresent());
        assertSame(second, store.getModel().orElseThrow());
    }

    /** A null model is rejected. */
    @Test
    void rejectsNull() {
        assertThrows(IllegalArgumentException.class,
                () -> new ActiveModelStore().setActiveModel(null));
    }

    /**
     * End to end: train a bigram on "abcabc...", hand it to the store as the app does,
     * and the generation side predicts "b" after "a".
     */
    @Test
    void generatesFromTheModelTrainModelProduced() throws GenerationException {
        ActiveModelStore store = new ActiveModelStore();
        Corpus corpus = new Corpus(Collections.emptyList()) {
            @Override
            public String getFullText() {
                return "abc".repeat(50);
            }
        };
        new LanguageModelTrainer(new DefaultModelFactory(), LanguageModelTrainer.BIGRAM,
                store::setActiveModel)
                .train(corpus, new TrainModelInputData(1, 1, 8, 16, 8, 200, 7, 0.1f),
                        (s, t, l) -> { });

        ModelGeneration generation = store.getActiveModel().orElseThrow();
        int next = best(generation.nextTokenScore(generation.encode("a")));

        assertEquals("b", generation.decode(next));
    }

    /** The scores are one value per token ID: the last row of the model's output. */
    @Test
    void nextTokenScoreIsTheLastRowOfTheModelOutput() throws GenerationException {
        TransformerModel model = smallTransformer();
        TrainedModelGeneration generation = new TrainedModelGeneration(model);

        Tensor scores = generation.nextTokenScore(new int[] {0, 1, 2});

        assertArrayEquals(new int[] {3}, scores.shape());
        float[] all = model.forward(new int[] {0, 1, 2}).data().toArray();
        assertArrayEquals(new float[] {all[6], all[7], all[8]}, scores.toArray(), 0f);
    }

    /** A context longer than the model's context length only uses its most recent tokens. */
    @Test
    void longContextUsesOnlyTheMostRecentTokens() throws GenerationException {
        TrainedModelGeneration generation = new TrainedModelGeneration(smallTransformer());

        Tensor fromLong = generation.nextTokenScore(new int[] {2, 2, 0, 1, 2, 1});
        Tensor fromRecent = generation.nextTokenScore(new int[] {0, 1, 2, 1});

        assertArrayEquals(fromRecent.toArray(), fromLong.toArray(), 0f);
    }

    /** The context length comes from the model's settings. */
    @Test
    void contextLengthComesFromTheModel() {
        assertEquals(4, new TrainedModelGeneration(smallTransformer()).getContextLength());
    }

    /** Encoding and decoding use the model's vocabulary. */
    @Test
    void encodesAndDecodesWithTheModelsVocabulary() throws GenerationException {
        TrainedModelGeneration generation = new TrainedModelGeneration(smallTransformer());

        assertArrayEquals(new int[] {2, 0, 1}, generation.encode("cab"));
        assertEquals("c", generation.decode(2));
    }

    /** A prompt with a character the model has never seen gets a clear message for the user. */
    @Test
    void unknownCharacterGivesClearMessage() {
        TrainedModelGeneration generation = new TrainedModelGeneration(smallTransformer());

        GenerationException e =
                assertThrows(GenerationException.class, () -> generation.encode("abz"));

        assertEquals("Character 'z' at index 2 is not in the vocabulary", e.getMessage());
    }

    /** A token ID outside the vocabulary is a generation failure, not a crash. */
    @Test
    void decodingAnUnknownTokenFails() {
        TrainedModelGeneration generation = new TrainedModelGeneration(smallTransformer());

        assertThrows(GenerationException.class, () -> generation.decode(7));
    }

    /** An empty context is rejected. */
    @Test
    void emptyContextIsRejected() {
        TrainedModelGeneration generation = new TrainedModelGeneration(smallTransformer());

        assertThrows(GenerationException.class, () -> generation.nextTokenScore(new int[0]));
    }

    /** Only character-level models can be used for generation for now. */
    @Test
    void rejectsNonCharacterTokenizers() {
        Tokenizer bpe = new Tokenizer() {
            @Override
            public String type() {
                return "bpe";
            }

            @Override
            public List<String> tokens() {
                return List.of("a", "b", "c");
            }

            @Override
            public List<int[]> merges() {
                return List.of();
            }
        };
        TransformerModel model =
                new TransformerModel(BasicModelConfig.transformer(3, 4, 8, 1, 2, 16), bpe, 1);

        assertThrows(IllegalArgumentException.class, () -> new TrainedModelGeneration(model));
    }

    @Test
    void saveLoadSeesTheSameModelAsGenerateText() {
        ActiveModelStore store = new ActiveModelStore();
        assertTrue(store.currentModel().isEmpty());

        TransformerModel trained = smallTransformer();
        store.setActiveModel(trained);

        assertSame(trained, store.currentModel().orElseThrow());
    }

    @Test
    void loadedModelReplacesTheTrainedOneForGeneration() throws GenerationException {
        ActiveModelStore store = new ActiveModelStore();
        store.setActiveModel(smallTransformer());
        TransformerModel loaded = new TransformerModel(
                BasicModelConfig.transformer(3, 2, 8, 1, 2, 16), TOKENIZER, 2);

        store.setCurrentModel(loaded);

        assertSame(loaded, store.getModel().orElseThrow());
        assertEquals(2, store.getActiveModel().orElseThrow().getContextLength());
    }

    @Test
    void rejectsLoadedModelsThatCannotGenerate() {
        ActiveModelStore store = new ActiveModelStore();
        TransformerModel previous = smallTransformer();
        store.setActiveModel(previous);
        Model notTrainable = new Model() {
            @Override
            public LinkedHashMap<String, Tensor> parameters() {
                return new LinkedHashMap<>();
            }

            @Override
            public ModelConfig config() {
                return BasicModelConfig.bigram(3, 4);
            }

            @Override
            public Tokenizer tokenizer() {
                return TOKENIZER;
            }

            @Override
            public void loadParameters(Map<String, Tensor> parameters) {
            }
        };

        IllegalArgumentException error = assertThrows(IllegalArgumentException.class,
                () -> store.setCurrentModel(notTrainable));
        assertEquals("Can't generate with a bigram model", error.getMessage());
        assertThrows(IllegalArgumentException.class, () -> store.setCurrentModel(null));
        assertSame(previous, store.getModel().orElseThrow());
    }
}
