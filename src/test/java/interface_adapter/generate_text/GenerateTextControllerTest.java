package interface_adapter.generate_text;

import org.junit.jupiter.api.Test;
import use_case.generate_text.GenerateTextInputData;

import java.util.ArrayList;
import java.util.List;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * Unit tests for {@link GenerateTextController}.
 *
 * <p>Recording input boundaries capture the request and the worker's interrupt
 * flag. The overlap and Stop tests hold a monitor to keep the first worker alive
 * until the controller receives the second action.</p>
 */
class GenerateTextControllerTest {

    @Test
    void forwardsTheExactInputsOnce() throws InterruptedException {
        List<GenerateTextInputData> receivedRequests = new ArrayList<>();
        GenerateTextController controller = new GenerateTextController(receivedRequests::add);

        String prompt = "  First line\nSecond line  ";
        controller.execute(prompt, 12, 0.75f);
        controller.awaitCompletion();

        assertEquals(1, receivedRequests.size());
        GenerateTextInputData request = receivedRequests.get(0);
        assertEquals(prompt, request.getPrompt());
        assertEquals(12, request.getMaxTokens());
        assertEquals(0.75f, request.getTemperature());
    }

    @Test
    void executeRunsTheUseCaseOffTheCallingThread() throws InterruptedException {
        Thread callingThread = Thread.currentThread();
        List<Boolean> ranInBackground = new ArrayList<>();

        GenerateTextController controller = new GenerateTextController(
                request -> ranInBackground.add(Thread.currentThread() != callingThread));

        controller.execute("Hello", 12, 0.75f);
        controller.awaitCompletion();

        assertEquals(List.of(true), ranInBackground);
    }

    @Test
    void rejectsOverlappingRequestAndAcceptsNextRun() throws InterruptedException {
        Object gate = new Object();
        List<String> prompts = new ArrayList<>();

        GenerateTextController controller = new GenerateTextController(request -> {
            synchronized (gate) {
                prompts.add(request.getPrompt());
            }
        });

        // Hold the gate so the first worker is still running during the second call.
        synchronized (gate) {
            assertTrue(controller.execute("First", 1, 1f));
            assertFalse(controller.execute("Duplicate", 1, 1f));
        }
        controller.awaitCompletion();

        assertTrue(controller.execute("Next", 1, 1f));
        controller.awaitCompletion();
        assertEquals(List.of("First", "Next"), prompts);
    }

    @Test
    void stopInterruptsTheActiveGenerationThread() throws InterruptedException {
        Object gate = new Object();
        List<Boolean> interrupted = new ArrayList<>();

        GenerateTextController controller = new GenerateTextController(request -> {
            synchronized (gate) {
                interrupted.add(Thread.currentThread().isInterrupted());
            }
        });

        synchronized (gate) {
            controller.execute("Hello", 5, 1f);
            controller.stop();
        }
        controller.awaitCompletion();

        assertEquals(List.of(true), interrupted);
    }

    @Test
    void stopBeforeFirstRequestAndAfterCompletionAllowsAnotherRun() throws InterruptedException {
        List<String> prompts = new ArrayList<>();
        GenerateTextController controller =
                new GenerateTextController(request -> prompts.add(request.getPrompt()));

        controller.stop();
        controller.awaitCompletion();

        assertTrue(controller.execute("First", 1, 1f));
        controller.awaitCompletion();
        controller.stop();

        assertTrue(controller.execute("Next", 1, 1f));
        controller.awaitCompletion();

        assertEquals(List.of("First", "Next"), prompts);
    }
}