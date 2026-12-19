const toggle = document.querySelector('.slide-toggle');
const slides = document.getElementById('slides-panel');
const embed = slides.querySelector('template');
const viewer = slides.querySelector('.local-slides');
let showFirstSlide;

if (viewer) {
  const image = viewer.querySelector('.slide-image');
  const number = viewer.querySelector('.slide-number');
  const previous = viewer.querySelector('[data-step="-1"]');
  const next = viewer.querySelector('[data-step="1"]');
  const total = Number(viewer.dataset.slides);
  const title = document.querySelector('h1').textContent;
  let index = 1;

  function showSlide() {
    image.src = 'assets/slides/' + index + '.webp';
    image.alt = title + ', slide ' + index + ' of ' + total;
    number.textContent = index + ' / ' + total;
    previous.setAttribute('aria-disabled', index === 1);
    next.setAttribute('aria-disabled', index === total);
  }

  function stepSlide(delta) {
    const destination = index + delta;
    if (destination >= 1 && destination <= total) {
      index = destination;
      showSlide();
    }
  }

  previous.addEventListener('click', () => stepSlide(-1));
  next.addEventListener('click', () => stepSlide(1));
  slides.addEventListener('keydown', event => {
    if (event.key === 'ArrowLeft' || event.key === 'ArrowRight') {
      event.preventDefault();
      stepSlide(event.key === 'ArrowLeft' ? -1 : 1);
    }
  });
  showFirstSlide = () => {
    if (!image.hasAttribute('src')) showSlide();
  };
}

toggle.hidden = false;
toggle.addEventListener('click', () => {
  const open = slides.hidden;
  slides.hidden = !open;
  toggle.setAttribute('aria-expanded', open);
  if (open) {
    if (embed?.isConnected) embed.replaceWith(embed.content.cloneNode(true));
    showFirstSlide?.();
  }
});
