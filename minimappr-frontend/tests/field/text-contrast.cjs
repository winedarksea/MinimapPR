// Finds visible text whose WCAG contrast with what is behind it is too low.

// Runs in the page. Disabled controls are exempt (WCAG 1.4.3).
function collectTextBelowContrast(minimumContrast) {
  const channels = (color) => {
    const [red, green, blue, alpha = 1] = color.match(/[\d.]+/g).map(Number);
    return { rgb: [red, green, blue], alpha };
  };
  const over = (front, alpha, back) => front.map((value, index) => value * alpha + back[index] * (1 - alpha));
  const luminance = (rgb) => {
    const [red, green, blue] = rgb.map((value) => {
      const share = value / 255;
      return share <= 0.04045 ? share / 12.92 : ((share + 0.055) / 1.055) ** 2.4;
    });
    return 0.2126 * red + 0.7152 * green + 0.0722 * blue;
  };
  const contrast = (one, other) => {
    const [light, dark] = [luminance(one), luminance(other)].sort((a, b) => b - a);
    return (light + 0.05) / (dark + 0.05);
  };
  const ancestorsFromPage = (element) => (element ? [...ancestorsFromPage(element.parentElement), element] : []);
  const behind = (element) =>
    ancestorsFromPage(element).reduce((back, ancestor) => {
      const { rgb, alpha } = channels(getComputedStyle(ancestor).backgroundColor);
      return over(rgb, alpha, back);
    }, [255, 255, 255]);
  const opacityOf = (element) =>
    ancestorsFromPage(element).reduce((product, ancestor) => product * Number(getComputedStyle(ancestor).opacity), 1);
  const check = (element, style, text) => {
    const back = behind(element);
    const { rgb, alpha } = channels(style.color);
    const ratio = contrast(over(rgb, alpha * opacityOf(element), back), back);
    return ratio < minimumContrast ? [`${text.slice(0, 40)}: ${ratio.toFixed(2)}`] : [];
  };

  const found = [];
  const walker = document.createTreeWalker(document.body, NodeFilter.SHOW_TEXT);
  while (walker.nextNode()) {
    const text = walker.currentNode.textContent.trim();
    const element = walker.currentNode.parentElement;
    if (text && element.checkVisibility() && !element.closest(":disabled, script, style")) {
      found.push(...check(element, getComputedStyle(element), text));
    }
  }
  for (const input of document.querySelectorAll("input[placeholder]")) {
    found.push(...check(input, getComputedStyle(input, "::placeholder"), `placeholder ${input.placeholder}`));
  }
  return found;
}

const textBelowContrast = (page, minimumContrast) => page.evaluate(collectTextBelowContrast, minimumContrast);

module.exports = { textBelowContrast };
