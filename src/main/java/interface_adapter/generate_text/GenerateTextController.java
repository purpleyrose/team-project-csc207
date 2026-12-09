package interface_adapter.generate_text;

import use_case.generate_text.GenerateTextInputBoundary;
import use_case.generate_text.GenerateTextInputData;

/**
 * Converts Generate screen inputs into a request for the Generate Text use case.
 *
 * <p>Each accepted request runs on its own background thread. Another request
 * can start once that thread exits. {@link #stop()} interrupts the current worker.</p>
 */
public class GenerateTextController {
    /** Executes each accepted request on the worker thread. */
    private final GenerateTextInputBoundary interactor;
    /** The current or most recent worker, or {@code null} before the first request. */
    private Thread generationThread;

    /**
     * Creates a controller that forwards generation requests to the input boundary.
     *
     * @param interactor the use case that handles generation requests
     */
    public GenerateTextController(GenerateTextInputBoundary interactor) {
        this.interactor = interactor;
    }

    /**
     * Starts generation on a background thread so the Swing window stays responsive.
     *
     * @param prompt      the prompt as entered, including spaces and line breaks
     * @param maxTokens   the maximum number of new tokens to generate
     * @param temperature the sampling temperature
     * @return {@code true} if a worker started, or {@code false} if the previous worker is still
     *     alive
     */
    public synchronized boolean execute(String prompt, int maxTokens, float temperature) {
        if (generationThread != null && generationThread.isAlive()) {
            return false;
        }

        GenerateTextInputData request = new GenerateTextInputData(prompt, maxTokens, temperature);
        generationThread = new Thread(() -> interactor.execute(request), "text-generation");
        generationThread.setDaemon(true);
        generationThread.start();
        return true;
    }

    /**
     * Interrupts the current generation worker if it is alive. The use case
     * reports its final outcome asynchronously through the presenter.
     */
    public synchronized void stop() {
        if (generationThread != null && generationThread.isAlive()) {
            generationThread.interrupt();
        }
    }

    /**
     * Waits for the current generation request to finish. Used by controller tests.
     *
     * @throws InterruptedException if the waiting thread is interrupted
     */
    void awaitCompletion() throws InterruptedException {
        Thread worker;
        synchronized (this) {
            worker = generationThread;
        }
        if (worker != null) {
            worker.join();
        }
    }
}