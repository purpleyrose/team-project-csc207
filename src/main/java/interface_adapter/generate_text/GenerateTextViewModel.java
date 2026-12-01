package interface_adapter.generate_text;

import java.util.ArrayList;
import java.util.List;

/** Holds the Generate screen's state and notifies listeners after an update. */
public class GenerateTextViewModel {
    private final GenerateTextState state = new GenerateTextState();
    private final List<Runnable> listeners = new ArrayList<>();

    /**
     * Returns the state shared by the presenter and the Generate view.
     *
     * @return the current {@link GenerateTextState}
     */
    public GenerateTextState getState() {
        return state;
    }

    /**
     * Registers a listener that can read the updated state when notified.
     *
     * @param listener the callback to run when {@link #fireStateChange()} is called
     */
    public void addListener(Runnable listener) {
        listeners.add(listener);
    }

    /** Runs listeners in registration order on the calling thread. */
    public void fireStateChange() {
        for (Runnable listener : listeners) {
            listener.run();
        }
    }
}
