package use_case.save_load_model;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertSame;

import entities.Model;
import java.io.IOException;
import java.nio.file.NoSuchFileException;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import org.junit.jupiter.api.Test;
import use_case.save_load_model.SaveLoadFakes.FakeActiveModel;
import use_case.save_load_model.SaveLoadFakes.FakeModel;
import use_case.save_load_model.SaveLoadFakes.FakeWeights;

/** Exercises Load Model with an in-memory store and gateway. */
class LoadModelInteractorTest {
    private final Path path = Path.of("models", "hamlet.tgsw");
    private final FakeActiveModel activeModel = new FakeActiveModel();
    private final FakeWeights weights = new FakeWeights();
    private final List<String> events = new ArrayList<>();
    private final LoadModelInteractor load = new LoadModelInteractor(weights, activeModel,
            new LoadModelOutputBoundary() {
                @Override
                public void prepareSuccessView(LoadModelOutputData outputData) {
                    events.add("loaded " + outputData);
                }

                @Override
                public void prepareFailureView(String message) {
                    events.add(message);
                }
            });

    @Test
    void makesTheLoadedModelActiveAndSummarisesIt() {
        Model loaded = new FakeModel("transformer", 65, 32);
        weights.behaviour = (read, unused) -> loaded;

        load.execute(new LoadModelInputData(path));

        assertEquals(List.of("load " + path), weights.calls);
        assertSame(loaded, activeModel.model);
        assertEquals(List.of("loaded "
                + new LoadModelOutputData("hamlet.tgsw", "transformer", 65, 32)),
                events);
    }

    @Test
    void replacesThePreviousActiveModel() {
        activeModel.model = new FakeModel("bigram", 65, 1);
        Model loaded = new FakeModel("transformer", 65, 32);
        weights.behaviour = (read, unused) -> loaded;

        load.execute(new LoadModelInputData(path));

        assertSame(loaded, activeModel.model);
    }

    @Test
    void explainsAnInvalidFileAndKeepsThePreviousModel() {
        Model previous = new FakeModel("bigram", 65, 1);
        activeModel.model = previous;
        weights.behaviour = (read, unused) -> {
            throw new InvalidWeightFileException("Checksum mismatch: file is corrupted");
        };

        load.execute(new LoadModelInputData(path));

        assertSame(previous, activeModel.model);
        assertEquals(List.of("hamlet.tgsw is not a valid model file.\n"
                + "Checksum mismatch: file is corrupted"),
                events);
    }

    @Test
    void reportsAnUnreadableFileAndKeepsThePreviousModel() {
        Model previous = new FakeModel("bigram", 65, 1);
        activeModel.model = previous;
        weights.behaviour = (read, unused) -> {
            throw new NoSuchFileException(read);
        };

        load.execute(new LoadModelInputData(path));

        assertSame(previous, activeModel.model);
        assertEquals(List.of("Could not open hamlet.tgsw.\n" + path), events);
    }

    @Test
    void reportsAnUnexpectedErrorWithoutLeavingAnEmptyLine() {
        weights.behaviour = (read, unused) -> {
            throw new IllegalStateException();
        };

        load.execute(new LoadModelInputData(path));

        assertEquals(null, activeModel.model);
        assertEquals(List.of("Could not open hamlet.tgsw."), events);
    }

    @Test
    void canRetryAfterFailure() {
        Model loaded = new FakeModel("bigram", 65, 1);
        weights.behaviour = (read, unused) -> {
            if (events.isEmpty()) {
                throw new IOException("Access denied");
            }
            return loaded;
        };

        load.execute(new LoadModelInputData(path));
        load.execute(new LoadModelInputData(path));

        assertSame(loaded, activeModel.model);
        assertEquals("Could not open hamlet.tgsw.\nAccess denied", events.get(0));
        assertEquals(2, events.size());
    }
}
