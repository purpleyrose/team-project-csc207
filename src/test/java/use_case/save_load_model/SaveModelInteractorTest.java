package use_case.save_load_model;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertSame;

import entities.Model;
import java.io.IOException;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import org.junit.jupiter.api.Test;
import use_case.save_load_model.SaveLoadFakes.FakeActiveModel;
import use_case.save_load_model.SaveLoadFakes.FakeModel;
import use_case.save_load_model.SaveLoadFakes.FakeWeights;

/** Exercises Save Model with an in-memory store and gateway. */
class SaveModelInteractorTest {
    private final Path path = Path.of("models", "hamlet.tgsw");
    private final FakeActiveModel activeModel = new FakeActiveModel();
    private final FakeWeights weights = new FakeWeights();
    private final List<String> events = new ArrayList<>();
    private final SaveModelInteractor save = new SaveModelInteractor(activeModel, weights,
            new SaveModelOutputBoundary() {
                @Override
                public void prepareSuccessView(SaveModelOutputData outputData) {
                    events.add("saved " + outputData.fileName());
                }

                @Override
                public void prepareFailureView(String message) {
                    events.add(message);
                }
            });

    @Test
    void writesTheActiveModelBeforeReportingSuccess() {
        Model model = new FakeModel("bigram", 65, 1);
        activeModel.model = model;
        weights.behaviour = (written, saved) -> {
            assertSame(model, saved);
            events.add("write");
            return null;
        };

        save.execute(new SaveModelInputData(path));

        assertEquals(List.of("save " + path), weights.calls);
        assertEquals(List.of("write", "saved hamlet.tgsw"), events);
    }

    @Test
    void asksForModelWhenNoneIsActiveAndWritesNothing() {
        save.execute(new SaveModelInputData(path));

        assertEquals(List.of(), weights.calls);
        assertEquals(List.of(SaveModelInteractor.NO_MODEL_MESSAGE), events);
    }

    @Test
    void reportsWriteFailureAndCanRetry() {
        activeModel.model = new FakeModel("bigram", 65, 1);
        weights.behaviour = (written, saved) -> {
            if (events.isEmpty()) {
                throw new IOException("Disk full");
            }
            return null;
        };

        save.execute(new SaveModelInputData(path));
        save.execute(new SaveModelInputData(path));

        assertEquals(List.of("Could not save hamlet.tgsw.\nDisk full", "saved hamlet.tgsw"),
                events);
    }

    @Test
    void reportsAnInconsistentModel() {
        activeModel.model = new FakeModel("bigram", 65, 1);
        weights.behaviour = (written, saved) -> {
            throw new IllegalArgumentException("Tokenizer size 64 does not match vocab_size 65");
        };

        save.execute(new SaveModelInputData(path));

        assertEquals(List.of("Could not save hamlet.tgsw.\n"
                + "Tokenizer size 64 does not match vocab_size 65"),
                events);
    }

    @Test
    void omitsAnEmptyErrorMessage() {
        activeModel.model = new FakeModel("bigram", 65, 1);
        weights.behaviour = (written, saved) -> {
            throw new IOException();
        };

        save.execute(new SaveModelInputData(path));

        assertEquals(List.of("Could not save hamlet.tgsw."), events);
    }
}
