package interface_adapter.save_load_model;

/** The outcome of the most recent Save Model or Load Model request. */
public enum SaveLoadModelStatus {
    /** Nothing has been saved or loaded yet. */
    IDLE,
    /** The active model was written to a file. */
    SAVED,
    /** A model was loaded and is now the active model. */
    LOADED,
    /** The last save or load failed; the active model is unchanged. */
    FAILED
}
