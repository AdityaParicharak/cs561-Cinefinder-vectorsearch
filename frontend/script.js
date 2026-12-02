
// ==========================================
// BACKEND API CONFIGURATION
// ==========================================

const API_URL = "/api/search";


// ==========================================
// HTML ELEMENTS
// ==========================================

const searchForm = document.getElementById("searchForm");

const descriptionInput = document.getElementById("description");

const yearFilter = document.getElementById("year");
const languageFilter = document.getElementById("language");
const genreFilter = document.getElementById("genre");
const ageFilter = document.getElementById("age");

const searchButton = document.getElementById("searchButton");

const characterCount = document.getElementById("characterCount");

const movieGrid = document.getElementById("movieGrid");
const resultCount = document.getElementById("resultCount");

const loading = document.getElementById("loading");
const emptyState = document.getElementById("emptyState");
const errorMessage = document.getElementById("errorMessage");

const movieModal = document.getElementById("movieModal");
const modalContent = document.getElementById("modalContent");

let activeRequest = null;


// ==========================================
// GENERATE YEAR OPTIONS
// ==========================================

const currentYear = new Date().getFullYear();

for (let year = currentYear; year >= 1900; year--) {

    const option = document.createElement("option");

    option.value = year;
    option.textContent = year;

    yearFilter.appendChild(option);
}


// ==========================================
// GENERATE AGE OPTIONS
// ==========================================

for (let age = 0; age <= 18; age++) {

    const option = document.createElement("option");

    option.value = age;

    option.textContent = age === 18
        ? "18+ Years"
        : `${age} Years Old`;

    ageFilter.appendChild(option);
}


// ==========================================
// CHARACTER COUNTER
// ==========================================

function updateCharacterCount() {

    characterCount.textContent =
        `${descriptionInput.value.length} / 2000`;

}

descriptionInput.addEventListener(
    "input",
    updateCharacterCount
);


// ==========================================
// EXAMPLE DESCRIPTION BUTTONS
// ==========================================

document.querySelectorAll(".example-button")
    .forEach(button => {

        button.addEventListener("click", () => {

            descriptionInput.value =
                button.dataset.description;

            updateCharacterCount();

            descriptionInput.focus();

        });

    });


// ==========================================
// ESCAPE BACKEND TEXT FOR SAFE DISPLAY
// ==========================================

function escapeHTML(value) {

    return String(value ?? "")
        .replaceAll("&", "&amp;")
        .replaceAll("<", "&lt;")
        .replaceAll(">", "&gt;")
        .replaceAll('"', "&quot;")
        .replaceAll("'", "&#039;");

}


// ==========================================
// VALIDATE POSTER URL
// ==========================================

function getPosterURL(value) {

    if (!value) {
        return "";
    }

    try {

        const url = new URL(value, API_URL);

        if (
            url.protocol === "http:" ||
            url.protocol === "https:"
        ) {
            return url.href;
        }

    } catch (error) {

        return "";

    }

    return "";
}


// ==========================================
// FORMAT MOVIE AGE
// ==========================================

function getMinimumAge(movie) {

    if (
        movie.minimum_age === null ||
        movie.minimum_age === undefined ||
        movie.minimum_age === ""
    ) {
        return null;
    }

    const age = Number(movie.minimum_age);

    return Number.isInteger(age) && age >= 0
        ? age
        : null;

}


function getAgeLabel(movie) {

    const age = getMinimumAge(movie);

    if (age === null) {

        return movie.age_rating
            ? movie.age_rating
            : "Not Rated";

    }

    if (age === 0) {
        return "All Ages";
    }

    return `${age}+`;
}


function getAgeDescription(movie) {

    const age = getMinimumAge(movie);

    if (age === null) {
        return "Suggested viewing age unavailable.";
    }

    if (age === 0) {
        return "Suggested for all ages.";
    }

    return `Suggested for viewers aged ${age} and above.`;
}


// ==========================================
// FORMAT SIMILARITY SCORE
// ==========================================

// Expected backend similarity:
// Cosine similarity between -1 and 1.

function getSimilarity(movie) {

    if (
        movie.similarity === null ||
        movie.similarity === undefined ||
        movie.similarity === ""
    ) {
        return null;
    }

    const score = Number(movie.similarity);

    if (
        !Number.isFinite(score) ||
        score < -1 ||
        score > 1
    ) {
        return null;
    }

    return score;

}


// ==========================================
// SHOW LOADING STATE
// ==========================================

function showLoading() {

    loading.classList.remove("hidden");

    emptyState.classList.add("hidden");

    errorMessage.classList.add("hidden");

    movieGrid.innerHTML = "";

    resultCount.textContent =
        "Searching for matching movies...";

    searchButton.disabled = true;

    searchButton.innerHTML = `
        <i class="fa-solid fa-spinner fa-spin"></i>
        Searching...
    `;

}


// ==========================================
// HIDE LOADING STATE
// ==========================================

function hideLoading() {

    loading.classList.add("hidden");

    searchButton.disabled = false;

    searchButton.innerHTML = `
        <i class="fa-solid fa-magnifying-glass"></i>
        Find Matching Movies
    `;

}


// ==========================================
// DISPLAY ERROR
// ==========================================

function showError(message) {

    errorMessage.textContent = message;

    errorMessage.classList.remove("hidden");

    resultCount.textContent =
        "Unable to complete search.";

}


// ==========================================
// SEMANTIC MOVIE SEARCH
// ==========================================

async function searchMovies(event) {

    event.preventDefault();

    const description = descriptionInput.value.trim();

    if (!description) {

        descriptionInput.focus();

        return;

    }

    // Cancel any previous search request.

    if (activeRequest) {
        activeRequest.abort();
    }

    const controller = new AbortController();

    activeRequest = controller;

    // Prepare data for backend.

    const searchData = {

        description: description,

        year: yearFilter.value
            ? Number(yearFilter.value)
            : null,

        language: languageFilter.value || null,

        genre: genreFilter.value || null,

        age: ageFilter.value !== ""
            ? Number(ageFilter.value)
            : null,

        limit: 10

    };

    showLoading();

    document.getElementById("results").scrollIntoView({
        behavior: "smooth"
    });

    const timeout = setTimeout(() => {
        controller.abort();
    }, 60000);

    try {

        // Send description and filters to backend.

        const response = await fetch(API_URL, {

            method: "POST",

            headers: {
                "Content-Type": "application/json"
            },

            body: JSON.stringify(searchData),

            signal: controller.signal

        });


        // Check server response.

        if (!response.ok) {

            throw new Error(
                `Backend returned HTTP ${response.status}`
            );

        }


        // Convert backend response to JavaScript.

        const data = await response.json();

        if (!Array.isArray(data.movies)) {

            throw new Error(
                "Invalid response format from backend."
            );

        }

        // Ignore outdated requests.

        if (activeRequest !== controller) {
            return;
        }

        // Display movies returned by vector search.

        displayMovies(data.movies);

    } catch (error) {

        if (activeRequest !== controller) {
            return;
        }

        console.error("Movie search error:", error);

        if (error.name === "AbortError") {

            showError(
                "The search timed out. Please try again."
            );

        } else {

            showError(
                "Unable to retrieve movies. Make sure the backend " +
                "is running on http://127.0.0.1:5001 and the " +
                "/api/search endpoint is available. " +
                error.message
            );

        }

    } finally {

        clearTimeout(timeout);

        if (activeRequest === controller) {

            activeRequest = null;

            hideLoading();

        }

    }

}


// ==========================================
// DISPLAY MATCHING MOVIES
// ==========================================

function displayMovies(movies) {

    movieGrid.innerHTML = "";

    errorMessage.classList.add("hidden");

    // Sort by descending vector similarity.

    const rankedMovies = [...movies].sort((a, b) => {

        const scoreA = getSimilarity(a) ?? -Infinity;
        const scoreB = getSimilarity(b) ?? -Infinity;

        return scoreB - scoreA;

    });

    resultCount.textContent =
        `${rankedMovies.length} matching movies found`;


    // No results returned.

    if (rankedMovies.length === 0) {

        emptyState.classList.remove("hidden");

        emptyState.innerHTML = `

            <div class="empty-icon">
                <i class="fa-solid fa-magnifying-glass"></i>
            </div>

            <h3>No matching movies found</h3>

            <p>
                Try adding more details to your description
                or removing some filters.
            </p>

        `;

        return;

    }

    emptyState.classList.add("hidden");


    // Generate movie result cards.

    rankedMovies.forEach((movie, index) => {

        const card = document.createElement("article");

        card.className = "movie-card";

        const similarity = getSimilarity(movie);

        const posterURL = getPosterURL(movie.poster_url);

        const title = escapeHTML(movie.title || "Untitled");

        const year = escapeHTML(movie.release_year ?? "Unknown");

        const genre = escapeHTML(movie.genre || "Unknown genre");

        const language = escapeHTML(
            movie.language || "Unknown language"
        );

        const description = escapeHTML(
            movie.description || "Description unavailable."
        );

        const ageRating = escapeHTML(
            movie.age_rating || "Not rated"
        );

        const similarityHTML = similarity === null

            ? `<div class="similarity-box">
                   Similarity score unavailable
               </div>`

            : `
                <div class="similarity-box">

                    <div class="similarity-heading">

                        <span>Cosine Similarity</span>

                        <span class="similarity-value">
                            ${similarity.toFixed(3)}
                        </span>

                    </div>

                    <div class="similarity-track">

                        <div class="similarity-fill"
                             style="width: ${Math.max(0, similarity) * 100}%">
                        </div>

                    </div>

                </div>
            `;


        card.innerHTML = `

            <div class="poster">

                <div class="poster-placeholder">

                    <i class="fa-solid fa-film"></i>

                    <span>${title}</span>

                </div>

                <span class="age-badge">
                    ${escapeHTML(getAgeLabel(movie))}
                </span>

                <span class="rank-badge">
                    #${index + 1} Match
                </span>

            </div>

            <div class="movie-info">

                <h3>${title}</h3>

                <p class="movie-meta">
                    ${year} • ${genre}
                </p>

                <p class="movie-meta">
                    ${language} • ${ageRating}
                </p>

                <p class="movie-description">
                    ${description}
                </p>

                <p class="age-description">

                    <i class="fa-solid fa-user-shield"></i>

                    ${escapeHTML(getAgeDescription(movie))}

                </p>

                ${similarityHTML}

                <button class="details-button">

                    View Movie Details

                    <i class="fa-solid fa-arrow-right"></i>

                </button>

            </div>

        `;


        // Add poster image if backend provides one.

        if (posterURL) {

            const image = document.createElement("img");

            image.src = posterURL;

            image.alt = `${movie.title || "Movie"} poster`;

            image.loading = "lazy";

            image.addEventListener("error", () => {
                image.remove();
            });

            const poster = card.querySelector(".poster");

            poster.insertBefore(
                image,
                poster.querySelector(".age-badge")
            );

        }


        // Open movie details.

        card.querySelector(".details-button")
            .addEventListener("click", () => {

                showMovieDetails(movie);

            });


        movieGrid.appendChild(card);

    });

}


// ==========================================
// MOVIE DETAILS POPUP
// ==========================================

function showMovieDetails(movie) {

    const similarity = getSimilarity(movie);

    modalContent.innerHTML = `

        <div class="section-tag">
            MOVIE OVERVIEW
        </div>

        <h2 class="modal-title">
            ${escapeHTML(movie.title || "Untitled")}
        </h2>

        <div class="modal-meta">

            Release Year:
            ${escapeHTML(movie.release_year ?? "Unknown")}

            <br>

            Language:
            ${escapeHTML(movie.language || "Unknown")}

            <br>

            Genre:
            ${escapeHTML(movie.genre || "Unknown")}

            <br>

            Cosine Similarity:
            ${similarity === null
                ? "Unavailable"
                : similarity.toFixed(3)}

        </div>

        <p class="modal-description">

            ${escapeHTML(
                movie.description || "Description unavailable."
            )}

        </p>

        <div class="modal-age">

            <strong>

                <i class="fa-solid fa-user-shield"></i>

                Who can watch this movie?

            </strong>

            <br>

            ${escapeHTML(getAgeDescription(movie))}

            <br>

            Classification:
            ${escapeHTML(movie.age_rating || "Not rated")}

            <br>

            Suggested ages are guidance, not official
            admission restrictions.

        </div>

    `;

    movieModal.showModal();

}


// ==========================================
// CLOSE MOVIE DETAILS
// ==========================================

document.getElementById("closeModal")
    .addEventListener("click", () => {

        movieModal.close();

    });

movieModal.addEventListener("click", event => {

    if (event.target === movieModal) {

        const bounds = movieModal.getBoundingClientRect();

        const outside =
            event.clientX < bounds.left ||
            event.clientX > bounds.right ||
            event.clientY < bounds.top ||
            event.clientY > bounds.bottom;

        if (outside) {
            movieModal.close();
        }

    }

});


// ==========================================
// RESET SEARCH
// ==========================================

searchForm.addEventListener("reset", () => {

    if (activeRequest) {

        activeRequest.abort();

        activeRequest = null;

    }

    hideLoading();

    movieGrid.innerHTML = "";

    errorMessage.classList.add("hidden");

    emptyState.classList.remove("hidden");

    characterCount.textContent = "0 / 2000";

    resultCount.textContent =
        "Your search results will appear here.";

    emptyState.innerHTML = `

        <div class="empty-icon">
            <i class="fa-solid fa-clapperboard"></i>
        </div>

        <h3>Your next favorite movie awaits.</h3>

        <p>
            Describe a movie above and discover
            stories that match your search.
        </p>

    `;

});


// ==========================================
// FORM SUBMISSION
// ==========================================

searchForm.addEventListener("submit", searchMovies);


// Ctrl + Enter or Command + Enter to search.

descriptionInput.addEventListener("keydown", event => {

    if (
        (event.ctrlKey || event.metaKey) &&
        event.key === "Enter"
    ) {

        event.preventDefault();

        searchForm.requestSubmit();

    }

});
