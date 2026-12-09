package app;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertSame;
import static org.junit.jupiter.api.Assertions.assertTrue;

import data_access.ActiveModelStore;
import data_access.TgswModelWeightsDataAccessObject;
import entities.CharTokenizer;
import entities.DefaultTokenizerFactory;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import model.BasicModelConfig;
import model.DefaultModelFactory;
import model.TransformerModel;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;
import torch.FastTensorFactory;
import use_case.generate_text.ModelGeneration;
import use_case.save_load_model.LoadModelInputData;
import use_case.save_load_model.LoadModelInteractor;
import use_case.save_load_model.LoadModelOutputBoundary;
import use_case.save_load_model.LoadModelOutputData;
import use_case.save_load_model.SaveModelInputData;
import use_case.save_load_model.SaveModelInteractor;
import use_case.save_load_model.SaveModelOutputBoundary;
import use_case.save_load_model.SaveModelOutputData;

/**
 * Saves a model from one store and loads it into another with the same pieces
 * {@link AppBuilder} wires together, as if the app were closed and opened again.
 */
class SaveLoadModelEndToEndTest {

    @TempDir
    Path dir;

    private final TgswModelWeightsDataAccessObject weights = new TgswModelWeightsDataAccessObject(
            new DefaultModelFactory(), new DefaultTokenizerFactory(), new FastTensorFactory());
    private final List<String> events = new ArrayList<>();

    private final SaveModelOutputBoundary savePresenter = new SaveModelOutputBoundary() {
        @Override
        public void prepareSuccessView(SaveModelOutputData outputData) {
            events.add("saved " + outputData.fileName());
        }

        @Override
        public void prepareFailureView(String message) {
            events.add(message);
        }
    };

    private final LoadModelOutputBoundary loadPresenter = new LoadModelOutputBoundary() {
        @Override
        public void prepareSuccessView(LoadModelOutputData outputData) {
            events.add("loaded " + outputData);
        }

        @Override
        public void prepareFailureView(String message) {
            events.add(message);
        }
    };

    @Test
    void savedModelGeneratesTheSameScoresAfterLoading() throws Exception {
        CharTokenizer tokenizer = CharTokenizer.fromText("to be or not to be\n");
        TransformerModel trained = new TransformerModel(
                BasicModelConfig.transformer(tokenizer.tokens().size(), 8, 16, 2, 4, 32),
                tokenizer, 207);
        ActiveModelStore before = new ActiveModelStore();
        before.setActiveModel(trained);
        Path file = dir.resolve("hamlet.tgsw");

        new SaveModelInteractor(before, weights, savePresenter)
                .execute(new SaveModelInputData(file));
        ActiveModelStore after = new ActiveModelStore();
        new LoadModelInteractor(weights, after, loadPresenter)
                .execute(new LoadModelInputData(file));

        assertEquals(List.of("saved hamlet.tgsw", "loaded " + new LoadModelOutputData(
                "hamlet.tgsw", "transformer", tokenizer.tokens().size(), 8)), events);
        ModelGeneration original = before.getActiveModel().orElseThrow();
        ModelGeneration reloaded = after.getActiveModel().orElseThrow();
        int[] prompt = original.encode("to be");
        assertArrayEquals(prompt, reloaded.encode("to be"));
        assertArrayEquals(original.nextTokenScore(prompt).toArray(),
                reloaded.nextTokenScore(prompt).toArray(), 0f);
    }

    @Test
    void corruptedFileLeavesTheTrainedModelActive() throws Exception {
        CharTokenizer tokenizer = CharTokenizer.fromText("abc");
        TransformerModel trained = new TransformerModel(
                BasicModelConfig.transformer(3, 4, 8, 1, 2, 16), tokenizer, 1);
        ActiveModelStore store = new ActiveModelStore();
        store.setActiveModel(trained);
        Path file = dir.resolve("broken.tgsw");
        new SaveModelInteractor(store, weights, savePresenter)
                .execute(new SaveModelInputData(file));
        byte[] bytes = Files.readAllBytes(file);
        bytes[bytes.length / 2] ^= 0x5A;
        Files.write(file, bytes);

        new LoadModelInteractor(weights, store, loadPresenter)
                .execute(new LoadModelInputData(file));

        assertSame(trained, store.getModel().orElseThrow());
        assertTrue(events.get(1).startsWith("broken.tgsw is not a valid model file."),
                events.get(1));
    }
}
