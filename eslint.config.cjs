const js = require("@eslint/js");
const html = require("eslint-plugin-html");
const globals = require("globals");

module.exports = [
  {
    ignores: [
      "**/_site/",
      "**/figures/",
      "**/data/",
      "**/images/",
      "**/notebooks/",
      "_includes/analytics*.html",
      "_includes/jquery.html",
      "_includes/popup.html",
      "_includes/slideshow*.html",
    ],
  },
  js.configs.recommended,
  // ESLint 8 did not report unused disable comments.
  { linterOptions: { reportUnusedDisableDirectives: "off" } },
  {
    files: ["**/*.{js,html}"],
    plugins: { html },
    languageOptions: {
      ecmaVersion: "latest",
      sourceType: "script",
    },
    rules: {
      eqeqeq: ["error", "always", { null: "ignore" }],
      "no-unused-vars": ["error", { args: "none", caughtErrors: "none" }],
      "no-console": "off",
      "prefer-const": "error",

      // Keep the ESLint 8 behaviour of eslint:recommended.
      "no-constant-condition": ["error", { checkLoops: true }],
      "no-extra-semi": "error",
      "no-inner-declarations": ["error", "functions", { blockScopedFunctions: "disallow" }],
      "no-mixed-spaces-and-tabs": "error",
      "no-shadow-restricted-names": ["error", { reportGlobalThis: false }],
      "no-constant-binary-expression": "off",
      "no-empty-static-block": "off",
      "no-unassigned-vars": "off",
      "no-unused-private-class-members": "off",
      "no-useless-assignment": "off",
      "preserve-caught-error": "off",
    },
  },
  {
    files: ["**/*.{js,html}"],
    ignores: ["tests/**/*.js"],
    languageOptions: {
      globals: {
        ...globals.browser,
        $: "readonly",
        jQuery: "readonly",
        MathJax: "readonly",
        Plotly: "readonly",
      },
    },
  },
  {
    files: ["tests/**/*.js"],
    languageOptions: {
      sourceType: "commonjs",
      globals: globals.node,
    },
  },
];
