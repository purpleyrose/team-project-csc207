package interface_adapter.save_load_model;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNotSame;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.nio.file.Path;
import java.util.Collections;
import java.util.ArrayList;
import java.util.List;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.TimeUnit;

import org.junit.jupiter.api.Test;

/** Checks that the controller runs one request at a time off the calling thread. */
class SaveLoadModelControllerTest {

    private final Path path = Path.of("models", "hamlet.tgsw");
    private final List<String> calls = Collections.synchronizedList(new ArrayList<>());
    private final List<Thread> threads = Collections.synchronizedList(new ArrayList<>());
    private final CountDownLatch release = new CountDownLatch(1);
    private volatile boolean block;

    private final SaveLoadModelController controller = new SaveLoadModelController(
            request -> record("save " + request.path()),
            request -> record("load " + request.path()));

    private void record(String call) {
        threads.add(Thread.currentThread());
        calls.add(call);
        if (block) {
            try {
                assertTrue(release.await(5, TimeUnit.SECONDS));
            } catch (InterruptedException error) {
                Thread.currentThread().interrupt();
            }
        }
    }

    @Test
    void savesOnABackgroundThread() throws InterruptedException {
        assertTrue(controller.save(path));
        controller.awaitCompletion();

        assertEquals(List.of("save " + path), calls);
        assertNotSame(Thread.currentThread(), threads.get(0));
        assertFalse(threads.get(0).isDaemon());
        assertFalse(controller.isBusy());
    }

    @Test
    void loadsOnABackgroundThread() throws InterruptedException {
        assertTrue(controller.load(path));
        controller.awaitCompletion();

        assertEquals(List.of("load " + path), calls);
        assertNotSame(Thread.currentThread(), threads.get(0));
    }

    @Test
    void refusesANewRequestWhileOneIsRunning() throws InterruptedException {
        block = true;
        assertTrue(controller.save(path));
        while (calls.isEmpty()) {
            Thread.onSpinWait();
        }

        assertTrue(controller.isBusy());
        assertFalse(controller.load(path));
        assertFalse(controller.save(path));

        release.countDown();
        controller.awaitCompletion();
        assertEquals(List.of("save " + path), calls);
    }

    @Test
    void acceptsTheNextRequestOnceTheLastFinishes() throws InterruptedException {
        controller.save(path);
        controller.awaitCompletion();
        assertTrue(controller.load(path));
        controller.awaitCompletion();

        assertEquals(List.of("save " + path, "load " + path), calls);
    }

    @Test
    void waitingBeforeAnyRequestReturnsImmediately() throws InterruptedException {
        controller.awaitCompletion();
        assertFalse(controller.isBusy());
    }
}
