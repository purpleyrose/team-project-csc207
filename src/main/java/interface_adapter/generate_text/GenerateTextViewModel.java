package interface_adapter.generate_text;

import java.util.ArrayList;
import java.util.List;

/** Holds the Generate screen's state and notifies listeners after an update. */
public class GenerateTextViewModel {
    /** State shared by the presenter and the Generate view for successive requests. */
    private final GenerateTextState state = new GenerateTextState();
    /** Callbacks in registration order. */
    private final List<Runnable> listeners = new ArrayList<>();

    /** Creates a view model with an idle generation state and no registered listeners. */
    public GenerateTextViewModel() {
    }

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

    /**
     * Runs listeners synchronously in registration order. A listener that updates
     * Swing components from a worker notification must schedule those changes on
     * the event dispatch thread.
     */
    public void fireStateChange() {
        for (Runnable listener : listeners) {
            listener.run();
        }
    }
}
