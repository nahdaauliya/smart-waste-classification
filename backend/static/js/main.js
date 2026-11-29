/* EcoSort — shared UI behaviour.
   Handles the responsive navigation menu and the home-page scroll spy. */

document.addEventListener('DOMContentLoaded', () => {
    const toggle = document.getElementById('nav-toggle');
    const nav = document.getElementById('primary-nav');

    if (toggle && nav) {
        const setOpen = (open) => {
            nav.classList.toggle('is-open', open);
            toggle.setAttribute('aria-expanded', String(open));
            toggle.setAttribute(
                'aria-label',
                open ? 'Tutup menu navigasi' : 'Buka menu navigasi'
            );
        };

        toggle.addEventListener('click', () => {
            setOpen(!nav.classList.contains('is-open'));
        });

        // Close the menu after choosing a destination.
        nav.addEventListener('click', (event) => {
            if (event.target.closest('a')) {
                setOpen(false);
            }
        });

        // Close when tapping outside or pressing Escape.
        document.addEventListener('click', (event) => {
            if (!nav.contains(event.target) && !toggle.contains(event.target)) {
                setOpen(false);
            }
        });

        document.addEventListener('keydown', (event) => {
            if (event.key === 'Escape') {
                setOpen(false);
            }
        });

        // Reset the mobile state when returning to a wider viewport.
        window.addEventListener('resize', () => {
            if (window.innerWidth > 900) {
                setOpen(false);
            }
        });
    }

    const navLinks = document.querySelectorAll('.nav-links a[href^="#"]');
    const sections = Array.from(navLinks)
        .map((link) => document.querySelector(link.getAttribute('href')))
        .filter(Boolean);

    if (!sections.length) return;

    function setActiveLink(id) {
        navLinks.forEach((link) => {
            link.classList.toggle(
                'active',
                link.getAttribute('href') === '#' + id
            );
        });
    }

    function updateActiveLink() {
        const navbar = document.querySelector('.navbar');
        const marker = navbar.offsetHeight + 24;
        let currentId = sections[0].id;

        sections.forEach((section) => {
            if (section.getBoundingClientRect().top <= marker) {
                currentId = section.id;
            }
        });

        const atBottom =
            window.innerHeight + window.scrollY >=
            document.documentElement.scrollHeight - 2;

        if (atBottom) {
            currentId = sections[sections.length - 1].id;
        }

        setActiveLink(currentId);
    }

    let scrolling = false;

    window.addEventListener(
        'scroll',
        () => {
            if (scrolling) return;

            scrolling = true;
            requestAnimationFrame(() => {
                updateActiveLink();
                scrolling = false;
            });
        },
        { passive: true }
    );

    window.addEventListener('resize', updateActiveLink);
    window.addEventListener('load', updateActiveLink);
    updateActiveLink();
});
