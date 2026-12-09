package interface_adapter.train_model;

import static org.junit.jupiter.api.Assertions.assertDoesNotThrow;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertNotSame;
import static org.junit.jupiter.api.Assertions.assertSame;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.util.ArrayList;
import java.util.List;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.TimeUnit;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Test;
import use_case.train_model.TrainModelInputBoundary;
import use_case.train_model.TrainModelInputData;

/**
 * Unit tests for {@link TrainModelController}.
 *
 * <p>The interactor is replaced with a fake input boundary that records every
 * {@link TrainModelInputData} it receives.</p>
 */
class TrainModelControllerTest {

    private static final float EPS = 1e-6f;

    /** Input boundary that records each request instead of training anything. */
    private static class RecordingInteractor implements TrainModelInputBoundary {
        final List<TrainModelInputData> received =
                java.util.Collections.synchronizedList(new ArrayList<>());

        @Override
        public void execute(TrainModelInputData inputData) {
            received.add(inputData);
        }
    }

    private RecordingInteractor interactor;
    private TrainModelController controller;

    /** Waits for the background run started by the last {@code execute} call. */
    private void await() {
        assertDoesNotThrow(() -> controller.awaitCompletion());
    }

    @BeforeEach
    void setUp() {
        interactor = new RecordingInteractor();
        controller = new TrainModelController(interactor);
    }

    @Test
    void executeCallsInteractorExactlyOnce() {
        controller.execute(2, 4, 64, 32, 8, 100, 42, 0.001f);
        await();

        assertEquals(1, interactor.received.size());
        assertNotNull(interactor.received.get(0));
    }

    @Test
    void everyArgumentEndsUpInTheMatchingInputDataField() {
        // All values are different so a swapped pair of arguments would be caught.
        controller.execute(3, 5, 7, 11, 13, 17, 19, 0.023f);
        await();

        TrainModelInputData data = interactor.received.get(0);
        assertEquals(3, data.getLayers());
        assertEquals(5, data.getHeads());
        assertEquals(7, data.getEmbeddingSize());
        assertEquals(11, data.getContextLength());
        assertEquals(13, data.getBatchSize());
        assertEquals(17, data.getTrainingSteps());
        assertEquals(19, data.getSeed());
        assertEquals(0.023f, data.getLearningRate(), EPS);
    }

    @Test
    void eachCallSendsItsOwnInputData() {
        controller.execute(1, 1, 16, 8, 2, 10, 0, 0.1f);
        await();
        controller.execute(6, 8, 256, 128, 32, 5000, 99, 0.0003f);
        await();

        assertEquals(2, interactor.received.size());
        TrainModelInputData first = interactor.received.get(0);
        TrainModelInputData second = interactor.received.get(1);
        assertNotSame(first, second);
        assertEquals(10, first.getTrainingSteps());
        assertEquals(5000, second.getTrainingSteps());
        assertEquals(99, second.getSeed());
    }

    @Test
    void valuesArePassedThroughWithoutValidation() {
        // The controller only packages input; checking values is not its job.
        controller.execute(0, -1, 0, 0, 0, 0, -7, -0.5f);
        await();

        TrainModelInputData data = interactor.received.get(0);
        assertEquals(0, data.getLayers());
        assertEquals(-1, data.getHeads());
        assertEquals(0, data.getTrainingSteps());
        assertEquals(-7, data.getSeed());
        assertEquals(-0.5f, data.getLearningRate(), EPS);
    }

    // ---------------------------------------------------------------------
    // Background thread and Stop
    // ---------------------------------------------------------------------

    /** Input boundary that blocks until interrupted, like a long training run. */
    private static class BlockingInteractor implements TrainModelInputBoundary {
        final CountDownLatch started = new CountDownLatch(1);
        volatile Thread ranOn;
        volatile boolean wasInterrupted;

        @Override
        public void execute(TrainModelInputData inputData) {
            ranOn = Thread.currentThread();
            started.countDown();
            try {
                Thread.sleep(10_000);
            } catch (InterruptedException e) {
                wasInterrupted = true;
            }
        }
    }

    @Test
    void executeRunsTheUseCaseOffTheCallingThread() {
        BlockingInteractor blocking = new BlockingInteractor();
        TrainModelController c = new TrainModelController(blocking);

        assertTrue(c.execute(1, 1, 16, 8, 2, 10, 0, 0.1f));
        assertDoesNotThrow(() -> assertTrue(blocking.started.await(5, TimeUnit.SECONDS)));

        assertNotSame(Thread.currentThread(), blocking.ranOn);
        assertTrue(c.isRunning());
        c.stop();
    }

    @Test
    void stopInterruptsTheRunningUseCase() throws InterruptedException {
        BlockingInteractor blocking = new BlockingInteractor();
        TrainModelController c = new TrainModelController(blocking);
        c.execute(1, 1, 16, 8, 2, 10, 0, 0.1f);
        assertTrue(blocking.started.await(5, TimeUnit.SECONDS));

        c.stop();
        c.awaitCompletion();

        assertTrue(blocking.wasInterrupted);
        assertFalse(c.isRunning());
    }

    @Test
    void executeIsIgnoredWhileRunIsInProgress() throws InterruptedException {
        BlockingInteractor blocking = new BlockingInteractor();
        TrainModelController c = new TrainModelController(blocking);
        c.execute(1, 1, 16, 8, 2, 10, 0, 0.1f);
        assertTrue(blocking.started.await(5, TimeUnit.SECONDS));
        Thread first = blocking.ranOn;

        assertFalse(c.execute(1, 1, 16, 8, 2, 10, 0, 0.1f));

        assertSame(first, blocking.ranOn);
        c.stop();
        c.awaitCompletion();
    }

    @Test
    void stopBeforeAnyRunDoesNothing() {
        assertDoesNotThrow(() -> controller.stop());
        assertFalse(controller.isRunning());
    }

    @Test
    void noInteractorCallBeforeExecute() {
        assertTrue(interactor.received.isEmpty());
    }
}
