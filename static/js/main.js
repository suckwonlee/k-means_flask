(function () {
    var body = document.body;
    var toggleButton = document.getElementById("theme-toggle");

    function applyTheme(theme) {
        if (theme === "dark") {
            body.classList.add("dark-mode");
            if (toggleButton) {
                toggleButton.textContent = "라이트 모드";
            }
        } else {
            body.classList.remove("dark-mode");
            if (toggleButton) {
                toggleButton.textContent = "다크 모드";
            }
        }
    }

    var storedTheme = null;
    try {
        storedTheme = window.localStorage.getItem("theme");
    } catch (e) {
        storedTheme = null;
    }

    if (storedTheme === "dark") {
        applyTheme("dark");
    } else {
        applyTheme("light");
    }

    if (toggleButton) {
        toggleButton.addEventListener("click", function () {
            var nextTheme = body.classList.contains("dark-mode") ? "light" : "dark";
            try {
                window.localStorage.setItem("theme", nextTheme);
            } catch (e) {
            }
            applyTheme(nextTheme);
        });
    }

    var dateForm = document.getElementById("date-search-form");
    var dateInput = document.getElementById("search-date");

    if (dateForm && dateInput) {
        dateForm.addEventListener("submit", function (event) {
            event.preventDefault();
            var value = dateInput.value;
            if (!value) {
                alert("이동할 날짜를 선택해 주세요.");
                return;
            }
            var url = "/day/" + value;
            window.location.href = url;
        });
    }
})();
