/**
 * A book in the library. Keeps track of how many copies are on the shelf.
 * Fields are private (encapsulation) and changed only through methods.
 */
public class Book {
    private final String bookId;
    private final String title;
    private final String author;
    private final String genre;
    private final int totalCopies;
    private int availableCopies;

    public Book(String bookId, String title, String author, String genre, int totalCopies) {
        this.bookId = bookId;
        this.title = title;
        this.author = author;
        this.genre = genre;
        this.totalCopies = totalCopies;
        this.availableCopies = totalCopies;
    }

    public String getBookId()       { return bookId; }
    public String getTitle()        { return title; }
    public String getAuthor()       { return author; }
    public String getGenre()        { return genre; }
    public int getTotalCopies()     { return totalCopies; }
    public int getAvailableCopies() { return availableCopies; }

    public boolean isAvailable() {
        return availableCopies > 0;
    }

    // Called when a member borrows this book
    public void issueCopy() {
        if (availableCopies > 0) {
            availableCopies--;
        }
    }

    // Called when a member returns this book
    public void returnCopy() {
        if (availableCopies < totalCopies) {
            availableCopies++;
        }
    }

    @Override
    public String toString() {
        return String.format("%-6s %-40s %-20s %d/%d on shelf",
                bookId, title, author, availableCopies, totalCopies);
    }
}
