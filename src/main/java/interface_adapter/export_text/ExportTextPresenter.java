package interface_adapter.export_text;

import interface_adapter.generate_text.GenerateTextViewModel;
import use_case.export_text.ExportTextOutputBoundary;

/** Delivers save results to the Generate view model independently of token updates. */
public final class ExportTextPresenter implements ExportTextOutputBoundary {
    /** Notifies the Generate screen when an export completes. */
    private final GenerateTextViewModel viewModel;

    /**
     * Creates the presenter for the Generate screen's Save Output action.
     *
     * @param viewModel the model observed by the Generate view
     */
    public ExportTextPresenter(GenerateTextViewModel viewModel) {
        this.viewModel = viewModel;
    }

    @Override
    public void prepareSuccessView() {
        viewModel.finishExport(null);
    }

    @Override
    public void prepareFailureView(String message) {
        viewModel.finishExport(message);
    }
}
