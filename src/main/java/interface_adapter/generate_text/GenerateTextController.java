package interface_adapter.generate_text;

import use_case.generate_text.GenerateTextInputBoundary;
import use_case.generate_text.GenerateTextInputData;

/**
 * Converts Generate screen inputs into a request for the Generate Text use case.
 */
public class GenerateTextController {
    private final GenerateTextInputBoundary interactor;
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
     * @return true if generation started, or false if a request is already running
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
     * Asks the current generation worker to stop by interrupting its thread.
     * Does nothing if no run is in progress.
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