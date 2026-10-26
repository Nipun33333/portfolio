/* Nipun Agarwal portfolio: progressive enhancement only. Content is fully visible without JS. */
(function () {
  var doc = document.documentElement;
  var reduce = window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches;
  if (!reduce && 'IntersectionObserver' in window) doc.classList.add('js');

  function ready(fn) { if (document.readyState !== 'loading') fn(); else document.addEventListener('DOMContentLoaded', fn); }

  ready(function () {
    // Reveal on scroll
    var items = document.querySelectorAll('.reveal');
    if (doc.classList.contains('js')) {
      var io = new IntersectionObserver(function (entries) {
        entries.forEach(function (e) { if (e.isIntersecting) { e.target.classList.add('in'); io.unobserve(e.target); } });
      }, { rootMargin: '0px 0px -8% 0px', threshold: 0.08 });
      items.forEach(function (el) { io.observe(el); });
      // Safety net: never leave content hidden
      setTimeout(function () { items.forEach(function (el) { el.classList.add('in'); }); }, 4000);
    }

    // Nav border on scroll
    var nav = document.querySelector('.nav');
    var onScroll = function () { if (nav) nav.classList.toggle('scrolled', window.scrollY > 8); };
    window.addEventListener('scroll', onScroll, { passive: true }); onScroll();

    // Project filters
    var buttons = document.querySelectorAll('[data-filter]');
    var cards = document.querySelectorAll('.card[data-cat]');
    buttons.forEach(function (btn) {
      btn.addEventListener('click', function () {
        var f = btn.getAttribute('data-filter');
        buttons.forEach(function (b) { var on = b === btn; b.classList.toggle('is-active', on); b.setAttribute('aria-pressed', on ? 'true' : 'false'); });
        cards.forEach(function (c) {
          var show = f === 'all' || c.getAttribute('data-cat') === f || (f === 'ai' && c.getAttribute('data-cat') === 'cv');
          c.hidden = !show;
          if (show) c.classList.add('in');
        });
      });
    });
  });
})();
