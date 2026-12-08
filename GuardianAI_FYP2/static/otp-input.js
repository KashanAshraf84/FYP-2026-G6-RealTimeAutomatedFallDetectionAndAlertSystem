// Turns a one-time-code text field into six digit boxes. The original field stays in the form
// (hidden) and receives the joined value, so the server side is unchanged. Without JS the plain field shows.
(function () {
  document.querySelectorAll('input[autocomplete="one-time-code"]').forEach(function (source) {
    var size = parseInt(source.getAttribute('maxlength'), 10) || 6;
    var wrap = document.createElement('div');
    wrap.className = 'otp-boxes';
    wrap.setAttribute('role', 'group');
    var boxes = [];
    for (var i = 0; i < size; i++) {
      var b = document.createElement('input');
      b.type = 'text';
      b.inputMode = 'numeric';
      b.maxLength = size;            // lets autofill / paste drop the whole code into one box
      b.autocomplete = i === 0 ? 'one-time-code' : 'off';
      b.setAttribute('aria-label', 'Digit ' + (i + 1) + ' of ' + size);
      if (source.getAttribute('aria-invalid') === 'true') b.setAttribute('aria-invalid', 'true');
      boxes.push(b);
      wrap.appendChild(b);
    }
    // the label now points at the first box
    var id = source.id;
    source.id = id + '_value';
    boxes[0].id = id;
    source.type = 'hidden';
    source.removeAttribute('autofocus');
    source.parentNode.insertBefore(wrap, source.nextSibling);

    function sync() {
      source.value = boxes.map(function (x) { return x.value; }).join('');
      boxes.forEach(function (x) { x.classList.toggle('filled', x.value !== ''); });
      if (source.value.length === size) {
        var form = source.form;
        var next = form && form.querySelector('input[type=password]');
        if (next && document.activeElement && boxes.indexOf(document.activeElement) !== -1) next.focus();
      }
    }
    function fill(from, digits) {
      for (var k = 0; k < digits.length && from + k < size; k++) boxes[from + k].value = digits[k];
      var last = Math.min(from + digits.length, size - 1);
      boxes[last].focus();
      sync();
    }

    (source.value || '').replace(/\D/g, '').split('').forEach(function (d, k) { if (k < size) boxes[k].value = d; });
    sync();

    boxes.forEach(function (b, i) {
      b.addEventListener('input', function () {
        var digits = b.value.replace(/\D/g, '');
        b.value = '';
        if (digits) fill(i, digits.split('')); else sync();
      });
      b.addEventListener('keydown', function (e) {
        if (e.key === 'Backspace' && !b.value && i > 0) {
          e.preventDefault();
          boxes[i - 1].value = '';
          boxes[i - 1].focus();
          sync();
        } else if (e.key === 'ArrowLeft' && i > 0) {
          e.preventDefault(); boxes[i - 1].focus();
        } else if (e.key === 'ArrowRight' && i < size - 1) {
          e.preventDefault(); boxes[i + 1].focus();
        }
      });
      b.addEventListener('focus', function () { b.select(); });
      b.addEventListener('paste', function (e) {
        var text = (e.clipboardData || window.clipboardData).getData('text').replace(/\D/g, '');
        if (!text) return;
        e.preventDefault();
        fill(i, text.split(''));
      });
    });

    var firstEmpty = boxes.filter(function (x) { return !x.value; })[0];
    if (!document.querySelector('[autofocus]')) (firstEmpty || boxes[0]).focus();
  });
})();
