package interface_adapter.save_load_model;

import java.nio.file.Path;

import use_case.save_load_model.LoadModelInputBoundary;
import use_case.save_load_model.LoadModelInputData;
import use_case.save_load_model.SaveModelInputBoundary;
import use_case.save_load_model.SaveModelInputData;

/**
 * Runs Save Model and Load Model requests off the Swing event dispatch thread.
 *
 * <p>Only one request runs at a time, because both read or replace the active
 * model. The worker is not a daemon thread, so closing the window lets a save in
 * progress finish writing its file instead of leaving it half written.</p>
 */
public final class SaveLoadModelController {

    /** Handles save requests. */
    private final SaveModelInputBoundary saveInteractor;
    /** Handles load requests. */
    private final LoadModelInputBoundary loadInteractor;
    /** The thread of the current or most recent request, or {@code null} before the first. */
    private Thread worker;

    /**
     * Connects the controller to both use cases.
     *
     * @param saveInteractor the Save Model input boundary
     * @param loadInteractor the Load Model input boundary
     */
    public SaveLoadModelController(SaveModelInputBoundary saveInteractor,
                                   LoadModelInputBoundary loadInteractor) {
        this.saveInteractor = saveInteractor;
        this.loadInteractor = loadInteractor;
    }

    /**
     * Starts saving the active model to the given file. Does nothing if a save or
     * load is already running.
     *
     * @param path the file the user chose; an existing file is replaced
     * @return {@code true} if the save was started
     */
    public synchronized boolean save(Path path) {
        SaveModelInputData request = new SaveModelInputData(path);
        return start(() -> saveInteractor.execute(request));
    }

    /**
     * Starts loading a model from the given file. Does nothing if a save or load is
     * already running.
     *
     * @param path the file the user chose
     * @return {@code true} if the load was started
     */
    public synchronized boolean load(Path path) {
        LoadModelInputData request = new LoadModelInputData(path);
        return start(() -> loadInteractor.execute(request));
    }

    /**
     * Returns whether a save or load is running.
     *
     * @return {@code true} while the worker thread is alive
     */
    public synchronized boolean isBusy() {
        return worker != null && worker.isAlive();
    }

    /**
     * Runs the request on a new worker thread unless one is still running.
     *
     * @param request the use case call
     * @return {@code true} if the request was started
     */
    private boolean start(Runnable request) {
        if (isBusy()) {
            return false;
        }
        worker = new Thread(request, "save-load-model");
        worker.start();
        return true;
    }

    /**
     * Waits for the current request to finish. Used by tests.
     *
     * @throws InterruptedException if the waiting thread is interrupted
     */
    void awaitCompletion() throws InterruptedException {
        Thread current;
        synchronized (this) {
            current = worker;
        }
        if (current != null) {
            current.join();
        }
    }
}
