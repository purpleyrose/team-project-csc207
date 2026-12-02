package interface_adapter.generate_text;

import use_case.generate_text.GenerateTextOutputBoundary;

/**
 * Updates the Generate view model as decoded tokens and the final outcome arrive.
 * Each callback updates the shared state before notifying listeners on the calling thread.
 */
public class GenerateTextPresenter implements GenerateTextOutputBoundary {
    /** Holds the generated continuation and notifies the view after each update. */
    private final GenerateTextViewModel viewModel;


    /**
     * Creates a presenter for the Generate screen.
     *
     * @param viewModel the view model that holds the state and notifies listeners
     */
    public GenerateTextPresenter(GenerateTextViewModel viewModel) {
        this.viewModel = viewModel;
    }

    /**
     * Appends one decoded piece before notifying listeners of the updated continuation.
     *
     * @param text the text of the new token, including any whitespace
     */
    @Override
    public void prepareProgressView(String text) {
        viewModel.getState().appendText(text);
        viewModel.fireStateChange();
    }

    /** Marks generation as complete and notifies listeners. The view may still have tokens to display. */
    @Override
    public void prepareSuccessView() {
        viewModel.getState().finishGeneration();
        viewModel.fireStateChange();
    }

    /**
     * Records the failure and notifies listeners with the text received so far.
     *
     * @param message the explanation to show for the failed request
     */
    @Override
    public void prepareFailureView(String message) {
        viewModel.getState().failGeneration(message);
        viewModel.fireStateChange();
    }

    /** Marks the run as stopped and notifies listeners with the text received before the stop. */
    @Override
    public void prepareStoppedView() {
        viewModel.getState().stopGeneration();
        viewModel.fireStateChange();
    }
}
