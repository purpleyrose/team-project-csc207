package interface_adapter.save_load_model;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertSame;
import static org.junit.jupiter.api.Assertions.assertThrows;

import java.util.ArrayList;
import java.util.List;
import org.junit.jupiter.api.Test;

/** Checks the save/load view model's state and listeners. */
class SaveLoadModelViewModelTest {

    private final SaveLoadModelViewModel viewModel = new SaveLoadModelViewModel();

    @Test
    void startsIdleWithNoMessage() {
        assertSame(SaveLoadModelState.IDLE, viewModel.getState());
        assertEquals("", viewModel.getState().message());
    }

    @Test
    void notifiesEveryListenerAfterTheStateChanges() {
        SaveLoadModelState saved =
                new SaveLoadModelState(SaveLoadModelStatus.SAVED, "Saved model to a.tgsw.");
        List<String> events = new ArrayList<>();
        viewModel.addListener(() -> events.add("first " + viewModel.getState().status()));
        viewModel.addListener(() -> events.add("second " + viewModel.getState().status()));

        viewModel.setState(saved);

        assertSame(saved, viewModel.getState());
        assertEquals(List.of("first SAVED", "second SAVED"), events);
    }

    @Test
    void rejectsMissingValues() {
        assertThrows(IllegalArgumentException.class, () -> viewModel.setState(null));
        assertThrows(IllegalArgumentException.class, () -> new SaveLoadModelState(null, ""));
        assertThrows(IllegalArgumentException.class,
                () -> new SaveLoadModelState(SaveLoadModelStatus.FAILED, null));
    }
}
