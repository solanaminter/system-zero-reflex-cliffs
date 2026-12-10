/** @type {import('tailwindcss').Config} */
export default {
  content: ['./index.html', './src/**/*.{js,jsx}'],
  theme: {
    extend: {
      fontFamily: {
        sans: ['Inter', 'system-ui', 'sans-serif'],
        serif: ['"Source Serif 4"', 'Georgia', 'serif'],
        mono: ['"JetBrains Mono"', 'ui-monospace', 'monospace'],
      },
      colors: {
        ink: { 950: '#07090d', 900: '#0b0f16', 800: '#121826', 700: '#1c2536', 600: '#2a3548' },
        proceed: '#56B4E9',
        brake: '#E69F00',
        abstain: '#CC79A7',
        safe: '#009E73',
        danger: '#D55E00',
      },
    },
  },
  plugins: [],
}
