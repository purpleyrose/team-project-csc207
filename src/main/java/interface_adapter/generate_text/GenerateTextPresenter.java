package interface_adapter.generate_text;

import use_case.generate_text.GenerateTextOutputBoundary;

/**
 * Updates the Generate screen's state as text arrives. Each callback updates
 * the state before notifying listeners, so the view sees the latest result.
 * If generation fails, only text from the failed request is preserved.
 */
public class GenerateTextPresenter implements GenerateTextOutputBoundary {
    private final GenerateTextViewModel viewModel;


    /**
     * Creates a presenter for the Generate screen.
     *
     * @param viewModel the view model that holds the state and notifies listeners
     */
    public GenerateTextPresenter(GenerateTextViewModel viewModel) {
        this.viewModel = viewModel;
    }

    @Override
    public void prepareProgressView(String text) {
        currentGeneration().appendText(text);
        viewModel.fireStateChange();
    }

    @Override
    public void prepareSuccessView() {
        viewModel.getState().finishGeneration();
        viewModel.fireStateChange();
    }

    @Override
    public void prepareFailureView(String message) {
        currentGeneration().failGeneration(message);
        viewModel.fireStateChange();
    }

    /** The first callback for a request can be a failure before any text arrives. */
    private GenerateTextState currentGeneration() {
        GenerateTextState state = viewModel.getState();
        if (state.getStatus() != GenerateTextStatus.RUNNING) {
            state.startGeneration();
        }
        return state;
    }
}
