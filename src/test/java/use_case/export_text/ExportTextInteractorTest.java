package use_case.export_text;

import static org.junit.jupiter.api.Assertions.assertEquals;

import java.io.IOException;
import java.nio.file.FileAlreadyExistsException;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import org.junit.jupiter.api.Test;

/** Exercises the export input and output boundaries with an in-memory writer. */
class ExportTextInteractorTest {
    private final ExportDestination destination =
            ExportDestination.newFile(Path.of("continuation.txt"));
    private final List<String> events = new ArrayList<>();
    private final ExportTextOutputBoundary presenter = new ExportTextOutputBoundary() {
        @Override
        public void prepareSuccessView() {
            events.add("saved");
        }

        @Override
        public void prepareFailureView(String message) {
            events.add(message);
        }
    };

    @Test
    void writesTheSnapshotBeforeReportingSuccess() {
        String snapshot = "  雪 🌙\r\n";
        ExportDestination approved = ExportDestination.confirmedOverwrite(destination.path());
        ExportTextInteractor export = new ExportTextInteractor((selection, text) -> {
            assertEquals(approved, selection);
            assertEquals(snapshot, text);
            events.add("write");
        }, presenter);

        export.execute(new ExportTextInputData(approved, snapshot));

        assertEquals(List.of("write", "saved"), events);
    }

    @Test
    void explainsHowToRetryIfAnotherFileTookTheName() {
        ExportTextInteractor export = new ExportTextInteractor((selection, text) -> {
            throw new FileAlreadyExistsException(selection.path().toString());
        }, presenter);

        export.execute(new ExportTextInputData(destination, "text"));

        assertEquals(List.of("Could not save continuation.txt.\n"
                + "A file with this name now exists. Choose another name or confirm "
                + "replacement."), events);
    }

    @Test
    void reportsTheWritersErrorAndCanRetryTheSameSnapshot() {
        ExportTextInputData request = new ExportTextInputData(destination, "text");
        ExportTextInteractor export = new ExportTextInteractor((selection, text) -> {
            if (events.isEmpty()) {
                throw new IOException("Disk full");
            }
            assertEquals(request.displayedText(), text);
        }, presenter);

        export.execute(request);
        export.execute(request);

        assertEquals(List.of("Could not save continuation.txt.\nDisk full", "saved"), events);
    }
}
