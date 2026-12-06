package interface_adapter.save_load_model;

import use_case.save_load_model.LoadModelOutputBoundary;
import use_case.save_load_model.LoadModelOutputData;

/** Turns Load Model results into messages on the shared save/load view model. */
public final class LoadModelPresenter implements LoadModelOutputBoundary {

    /** Shown by the screens with the Save and Load buttons. */
    private final SaveLoadModelViewModel viewModel;

    /**
     * Creates the presenter.
     *
     * @param viewModel the view model to update
     */
    public LoadModelPresenter(SaveLoadModelViewModel viewModel) {
        this.viewModel = viewModel;
    }

    @Override
    public void prepareSuccessView(LoadModelOutputData outputData) {
        viewModel.setState(new SaveLoadModelState(SaveLoadModelStatus.LOADED, String.format(
                "Loaded %s: %s model, %d tokens, context length %d.",
                outputData.fileName(), outputData.architecture(),
                outputData.vocabSize(), outputData.contextLength())));
    }

    @Override
    public void prepareFailureView(String message) {
        viewModel.setState(new SaveLoadModelState(SaveLoadModelStatus.FAILED, message));
    }
}
