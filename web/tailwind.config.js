/** Samyoga – sd's PPI-Bench palette. Light values are the chosen hexes; dark are the
 *  Material 3 dark tones derived from them. Every pair was contrast-checked. */
export default {
  content: ['./index.html', './src/**/*.{js,jsx}'],
  darkMode: 'class',
  theme: {
    extend: {
      colors: {
        brand: { DEFAULT: '#005C55', accent: '#0F766E', light: '#80D5CB', onDark: '#003733' },
        ink: { DEFAULT: '#1A1C1B', soft: '#466460', mute: '#6E7977' },
        surface: { DEFAULT: '#F7FAF8', c: '#EBEFED', ch: '#E5E9E7', line: '#BDC9C6' },
        rust: { DEFAULT: '#9C573A', c: '#7F4025', text: '#763300', onDark: '#FFB68E' },
        night: { DEFAULT: '#101413', card: '#191C1B', input: '#272B2A', line: '#3F4947',
                 text: '#E0E3E1', mute: '#BEC9C6' },
        ok: '#15803D', warn: '#B45309', bad: '#BA1A1A',
        data: { model: '#0D9488', truth: '#9C573A' },
      },
      fontFamily: {
        display: ['Archivo', 'system-ui', 'sans-serif'],
        sans: ['"Reddit Sans"', 'system-ui', 'sans-serif'],
        mono: ['"Source Code Pro"', 'ui-monospace', 'monospace'],
      },
      borderRadius: { xl2: '1.125rem' },
      keyframes: {
        rise: { '0%': { opacity: 0, transform: 'translateY(8px)' }, '100%': { opacity: 1, transform: 'none' } },
        shimmer: { '0%': { backgroundPosition: '200% 0' }, '100%': { backgroundPosition: '-200% 0' } },
      },
      animation: { rise: 'rise .45s cubic-bezier(.22,.8,.3,1) both' },
    },
  },
  plugins: [],
}
