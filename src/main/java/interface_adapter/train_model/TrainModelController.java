package interface_adapter.train_model;

import use_case.train_model.TrainModelInputBoundary;
import use_case.train_model.TrainModelInputData;

/**
 * Controller responsible for handling requests to train a model.
 * <p>
 * This class receives training configuration parameters from the interface layer,
 * packages them into a {@link TrainModelInputData} object, and passes the input
 * data to the train model use case through the {@link TrainModelInputBoundary}.
 *
 * <p>Training can take minutes, so each run happens on its own background
 * thread instead of Swing's event dispatch thread, which keeps the window
 * responsive. {@link #stop()} interrupts that thread.</p>
 */
public class TrainModelController {
    private final TrainModelInputBoundary trainModelInteractor;
    /** The thread of the current or most recent run, or {@code null} before the first run. */
    private Thread trainingThread;

    /**
     * Constructs a {@code TrainModelController} with the given train model interactor.
     *
     * @param trainModelInteractor the input boundary used to execute the train model use case
     */
    public TrainModelController(TrainModelInputBoundary trainModelInteractor) {
        this.trainModelInteractor = trainModelInteractor;
    }

    /**
     * Starts the train model use case on a background thread with the provided
     * training configuration. Does nothing if a run is already in progress.
     *
     * @param layers the number of layers in the model
     * @param heads the number of attention heads in the model
     * @param embeddingSize the size of the model embeddings
     * @param contextLength the maximum context length used during training
     * @param batchSize the number of samples processed in each training batch
     * @param trainingSteps the total number of training steps to perform
     * @param seed the random seed used for reproducible training
     * @param learningRate the learning rate used during training
     * @return {@code true} if a run was started, {@code false} if one was already in progress
     */
    public boolean execute(int layers, int heads, int embeddingSize,
                        int contextLength, int batchSize, int trainingSteps,
                        int seed, float learningRate) {
        TrainModelInputData inputData = new TrainModelInputData(layers, heads,
                embeddingSize, contextLength, batchSize, trainingSteps, seed, learningRate);
        if (isRunning()) {
            return false;
        }
        trainingThread = new Thread(() -> trainModelInteractor.execute(inputData), "training");
        trainingThread.setDaemon(true); // closing the window should not wait for training
        trainingThread.start();
        return true;
    }

    /**
     * Asks the current run to stop. The trainer notices the interrupt and the
     * use case reports a stopped run. Does nothing if no run is in progress.
     */
    public void stop() {
        if (isRunning()) {
            trainingThread.interrupt();
        }
    }

    /**
     * Returns whether a run is in progress.
     *
     * @return {@code true} while the training thread is alive
     */
    public boolean isRunning() {
        return trainingThread != null && trainingThread.isAlive();
    }

    /**
     * Waits for the current run to finish. Used by tests.
     *
     * @throws InterruptedException if the waiting thread is interrupted
     */
    void awaitCompletion() throws InterruptedException {
        if (trainingThread != null) {
            trainingThread.join();
        }
    }
}
