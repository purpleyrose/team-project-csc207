package interface_adapter.generate_text;

import use_case.generate_text.GenerateTextOutputBoundary;

/**
 * Updates the Generate screen's state as text arrives. Each callback updates
 * the state before notifying listeners, so the view sees the latest result.
 * If generation fails, any text already displayed is preserved.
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
        GenerateTextState state = viewModel.getState();
        if (state.getStatus() != GenerateTextStatus.RUNNING) {
            state.startGeneration();
        }
        state.appendText(text);
        viewModel.fireStateChange();
    }

    @Override
    public void prepareSuccessView() {
        viewModel.getState().finishGeneration();
        viewModel.fireStateChange();
    }

    @Override
    public void prepareFailureView(String message) {
        viewModel.getState().failGeneration(message);
        viewModel.fireStateChange();
    }
}
