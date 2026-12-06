package interface_adapter.save_load_model;

import use_case.save_load_model.SaveModelOutputBoundary;
import use_case.save_load_model.SaveModelOutputData;

/** Turns Save Model results into messages on the shared save/load view model. */
public final class SaveModelPresenter implements SaveModelOutputBoundary {

    /** Shown by the screens with the Save and Load buttons. */
    private final SaveLoadModelViewModel viewModel;

    /**
     * Creates the presenter.
     *
     * @param viewModel the view model to update
     */
    public SaveModelPresenter(SaveLoadModelViewModel viewModel) {
        this.viewModel = viewModel;
    }

    @Override
    public void prepareSuccessView(SaveModelOutputData outputData) {
        viewModel.setState(new SaveLoadModelState(SaveLoadModelStatus.SAVED,
                "Saved model to " + outputData.fileName() + "."));
    }

    @Override
    public void prepareFailureView(String message) {
        viewModel.setState(new SaveLoadModelState(SaveLoadModelStatus.FAILED, message));
    }
}
