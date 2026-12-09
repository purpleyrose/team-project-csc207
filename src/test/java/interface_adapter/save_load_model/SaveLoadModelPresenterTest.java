package interface_adapter.save_load_model;

import static org.junit.jupiter.api.Assertions.assertEquals;

import java.util.ArrayList;
import java.util.List;
import org.junit.jupiter.api.Test;
import use_case.save_load_model.LoadModelOutputData;
import use_case.save_load_model.SaveModelOutputData;

/** Checks the messages both presenters put on the shared view model. */
class SaveLoadModelPresenterTest {

    private final SaveLoadModelViewModel viewModel = new SaveLoadModelViewModel();
    private final List<SaveLoadModelState> published = new ArrayList<>();

    SaveLoadModelPresenterTest() {
        viewModel.addListener(() -> published.add(viewModel.getState()));
    }

    @Test
    void reportsSuccessfulSave() {
        new SaveModelPresenter(viewModel)
                .prepareSuccessView(new SaveModelOutputData("hamlet.tgsw"));

        assertEquals(List.of(new SaveLoadModelState(SaveLoadModelStatus.SAVED,
                "Saved model to hamlet.tgsw.")), published);
    }

    @Test
    void summarisesTheLoadedModel() {
        new LoadModelPresenter(viewModel).prepareSuccessView(
                new LoadModelOutputData("hamlet.tgsw", "transformer", 65, 32));

        assertEquals(List.of(new SaveLoadModelState(SaveLoadModelStatus.LOADED,
                "Loaded hamlet.tgsw: transformer model, 65 tokens, context length 32.")),
                published);
    }

    @Test
    void passesFailureMessagesThroughUnchanged() {
        new SaveModelPresenter(viewModel)
                .prepareFailureView("Train or load a model before saving.");
        new LoadModelPresenter(viewModel)
                .prepareFailureView("hamlet.tgsw is not a valid model file.");

        assertEquals(List.of(
                new SaveLoadModelState(SaveLoadModelStatus.FAILED,
                        "Train or load a model before saving."),
                new SaveLoadModelState(SaveLoadModelStatus.FAILED,
                        "hamlet.tgsw is not a valid model file.")),
                published);
    }

    @Test
    void laterSuccessReplacesAnEarlierFailure() {
        new LoadModelPresenter(viewModel).prepareFailureView("Could not open a.tgsw.");
        new LoadModelPresenter(viewModel)
                .prepareSuccessView(new LoadModelOutputData("b.tgsw", "bigram", 65, 8));

        assertEquals(SaveLoadModelStatus.LOADED, viewModel.getState().status());
    }
}
