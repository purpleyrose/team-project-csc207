package interface_adapter.save_load_model;

import java.util.List;
import java.util.concurrent.CopyOnWriteArrayList;

/**
 * Holds the result of the latest Save Model or Load Model request for the screens
 * that show the Save and Load buttons.
 *
 * <p>Presenters update this from the background thread that ran the request, so
 * listeners are called on that thread. A Swing view must move its update onto the
 * event dispatch thread itself, as the training and Generate views already do.</p>
 */
public final class SaveLoadModelViewModel {

    /** The latest state; replaced, never mutated. */
    private volatile SaveLoadModelState state = SaveLoadModelState.IDLE;
    /** Notified after each change. */
    private final List<Runnable> listeners = new CopyOnWriteArrayList<>();

    /**
     * Returns the latest state.
     *
     * @return the state; never {@code null}
     */
    public SaveLoadModelState getState() {
        return state;
    }

    /**
     * Replaces the state and notifies every listener.
     *
     * @param newState the new state
     * @throws IllegalArgumentException if {@code newState} is {@code null}
     */
    public void setState(SaveLoadModelState newState) {
        if (newState == null) {
            throw new IllegalArgumentException("state must not be null");
        }
        state = newState;
        for (Runnable listener : listeners) {
            listener.run();
        }
    }

    /**
     * Registers a listener to call after each state change.
     *
     * @param listener the listener
     */
    public void addListener(Runnable listener) {
        listeners.add(listener);
    }
}
