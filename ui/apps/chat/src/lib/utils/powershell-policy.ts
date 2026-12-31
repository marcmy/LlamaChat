/**
 * Judges a PowerShell script by reading all of it: a small part of the language is understood, in which
 * every command, parameter and path is known, and anything else is refused, so that the user is asked.
 * Nothing is looked up or run. What a path may be is up to the caller.
 */

export interface PowerShellRules {
	/** The parts of a path or name are not sensitive, and the path is not on the network. */
	isReadable(path: string): boolean;
	/** In the working directory, from every folder the script may be in. */
	isInside(path: string): boolean;
	/** May be created or overwritten. Always false where writing is not allowed. */
	isWritable(path: string): boolean;
	/** Text that names something sensitive, wherever it stands. */
	isSensitive(text: string): boolean;
	/** The pattern can match the name of a sensitive file. */
	matchesSensitiveName(glob: string): boolean;
	/** The script moves to a folder; false when it may not. */
	enter(path: string): boolean;
	/** A git command that only reads. */
	isGitReadOnly(command: string): boolean;
}

/**
 * What a value can be. Only `text` and `files` may be used as a path.
 * - text: exactly these strings, as written in the script; `isOne` is one of them at a time
 * - files: files the script may read (or their paths)
 * - unnamed: files in the working directory, of which some may be sensitive by name
 * - data: strings, numbers and dates that are not known, and nothing else among them
 * - objects: anything else, such as files that must not be read, or objects that carry a path
 */
type Value = { kind: 'data' | 'files' | 'unnamed' | 'objects' } | { kind: 'text'; values: string[]; isOne?: boolean };

const DATA: Value = { kind: 'data' };
const FILES: Value = { kind: 'files' };
const UNNAMED: Value = { kind: 'unnamed' };
const OBJECTS: Value = { kind: 'objects' };
/** What the only string of a value can be. */
const oneText = (value: Value): string[] | null =>
	value.kind === 'text' && (value.isOne || value.values.length === 1) ? value.values : null;
/** One value after the other. */
const each = (value: Value): Value => (value.kind === 'text' ? { ...value, isOne: true } : value);
/** For what may be empty: `"$x\\name"` is then in the root of the drive, whatever $x would have been. */
const unsure = (value: Value): Value => (value.kind === 'text' ? DATA : value);

type Params = Record<string, 'path' | 'switch' | 'value'>;

interface Command {
	/** Kinds of the arguments without a name, in order; the last one goes for the rest. */
	positional: ('path' | 'value')[];
	params: Params;
	blocks?: boolean;
	run(call: Call): Value;
}

interface Call {
	input: Value | null;
	paths: Value[];
	/** Values by parameter, and those without a name by their place. */
	named: Map<string, Value>;
	unnamed: Value[];
	switches: Set<string>;
	blockValues: Value[];
	/** The source of the last block. */
	block: string;
	/** Runs once, and always. */
	isTop: boolean;
	hasTable: boolean;
	rules: PowerShellRules;
}

class Refused extends Error {}

function refuse(): never {
	throw new Refused();
}

const words = (text: string): string[] => text.split(' ').filter(Boolean);

function params(paths: string, values: string, switches = ''): Params {
	return Object.fromEntries([
		...words(paths).map((name) => [name, 'path']),
		...words(`${values} erroraction ea`).map((name) => [name, 'value']),
		...words(switches).map((name) => [name, 'switch'])
	]) as Params;
}

function join(values: readonly Value[]): Value {
	if (values.length === 0) return DATA;

	if (values.length === 1) return values[0];

	if (values.every(({ kind }) => kind === 'files')) return FILES;

	if (values.every(({ kind }) => kind === 'files' || kind === 'unnamed')) return UNNAMED;

	if (values.some(({ kind }) => kind !== 'data' && kind !== 'text')) return OBJECTS;

	const texts = values.flatMap((value) => (value.kind === 'text' ? value.values : []));

	return values.every(({ kind }) => kind === 'text') ? { kind: 'text', values: texts } : DATA;
}

const hasWildcard = (path: string): boolean => /[*?[\]]/.test(path);
const lastPart = (path: string): string => path.split(/[\\/]/).pop() ?? path;

/** Refuses a value as something to read; its content is seen when `content` is true. */
function checkRead(value: Value, rules: PowerShellRules, content: boolean): void {
	if (value.kind === 'files') return;

	if (value.kind !== 'text') refuse();

	for (const path of value.values) {
		if (/[[\]]/.test(path) || !rules.isReadable(path)) refuse();

		if (content && hasWildcard(path) && path.split(/[\\/]/).some((part) => hasWildcard(part) && rules.matchesSensitiveName(part))) {
			refuse();
		}
	}
}

function readsContent({ input, paths, rules }: Call): void {
	if (paths.length > 0) paths.forEach((path) => checkRead(path, rules, true));
	else if (input) checkRead(input, rules, true);
	else refuse();
}

function onlyText(value: Value | undefined): string[] {
	return value?.kind === 'text' ? value.values : refuse();
}

/** Folders and files by name. What may be read of them later depends on where they are and what they are called. */
function lists({ input, named, paths, rules, switches, unnamed }: Call, isListing: boolean): Value {
	const sources = paths.length > 0 ? paths : input ? [input] : [{ kind: 'text', values: ['.'] } as Value];

	sources.forEach((path) => checkRead(path, rules, false));

	const filters = [named.get('filter'), named.get('include'), isListing ? unnamed[1] : undefined].filter(
		(value) => value !== undefined
	);
	const isNamed = filters.some(
		(value) => value.kind === 'text' && value.values.every((glob) => !rules.matchesSensitiveName(glob))
	);

	if (named.has('include')) onlyText(named.get('include'));

	const isInside = sources.every(
		(source) => source.kind !== 'text' || source.values.every((path) => rules.isInside(path))
	);
	const isKnown = sources.every((source) =>
		source.kind === 'text'
			? source.values.every(
					(path) =>
						// a folder is given by its name, and lists whatever is in it
						(!isListing || hasWildcard(lastPart(path))) &&
						!path.split(/[\\/]/).some((part) => hasWildcard(part) && rules.matchesSensitiveName(part))
				)
			: !isListing
	);

	if (!isInside) return OBJECTS;

	return isNamed || isKnown || (isListing && switches.has('directory')) ? FILES : UNNAMED;
}

function writes(value: Value | undefined, rules: PowerShellRules): void {
	const paths = onlyText(value);

	if (paths.length === 0 || paths.some((path) => hasWildcard(path) || !rules.isWritable(path))) refuse();
}

/** Properties that hold a string, number or date, and those that hold the path of a file. */
const PLAIN_PROPERTIES = new Set(
	words(
		'line linenumber length count basename extension value lastwritetime creationtime lastaccesstime mode ' +
			'attributes exists isreadonly year month day hash algorithm id cpu workingset workingset64 ' +
			'processname productversion fileversion lines words characters sum average maximum minimum'
	)
);
const PATH_PROPERTIES = new Set(words('fullname name path filename directoryname'));

function property(value: Value, name: string): Value {
	// what stands in JSON can have any property itself
	if (value.kind === 'objects') return OBJECTS;

	if (PLAIN_PROPERTIES.has(name)) return DATA;

	return value.kind === 'files' && PATH_PROPERTIES.has(name) ? FILES : OBJECTS;
}

/** `$_.Extension -eq '.ts' -and ...` lets no sensitive file through. */
function namesFiles(block: string, rules: PowerShellRules): boolean {
	const test =
		/^\s*\$_\.(?:(extension)\s+-(?:eq|in)|name\s+-like)\s+\(?('[^'"$]+'(?:\s*,\s*'[^'"$]+')*)\)?\s*(?:$|-and\s)/i.exec(block);

	if (!test || /-(?:x?or|not)\b/i.test(block)) return false;

	return test[2]
		.split(',')
		.map((name) => name.trim().slice(1, -1))
		.every((name) => !rules.matchesSensitiveName(test[1] ? `*${name}` : name));
}

const passes = ({ input }: Call): Value => unsure(input ?? refuse());
const CONTENT_PARAMS = 'encoding delimiter filter include exclude';
const LIST: Command = {
	params: params('path literalpath', 'filter include exclude depth attributes', 'recurse force file directory name hidden system readonly'),
	positional: ['path', 'value'],
	run: (call) => lists(call, true)
};
const FORMAT: Command = {
	params: params('', 'property groupby width', 'autosize wrap hidetableheaders'),
	positional: ['value'],
	run: (call) => (call.input ? DATA : refuse())
};
const WRITE_CONTENT: Command = {
	params: params('', 'path literalpath value encoding', 'force nonewline'),
	positional: ['value'],
	run: ({ named, rules, unnamed }) => {
		writes(named.get('path') ?? named.get('literalpath') ?? unnamed[0], rules);

		return DATA;
	}
};
const COMMANDS: Record<string, Command> = {
	'compare-object': {
		params: params('', 'referenceobject differenceobject property syncwindow', 'includeequal excludedifferent passthru casesensitive'),
		positional: ['value'],
		run: () => OBJECTS
	},
	'convertfrom-json': {
		params: params('', 'inputobject depth', 'ashashtable'),
		positional: ['value'],
		run: () => OBJECTS
	},
	'convertto-json': {
		params: params('', 'inputobject depth', 'compress'),
		positional: ['value'],
		run: () => DATA
	},
	'copy-item': {
		params: params('path literalpath', 'destination', 'force'),
		positional: ['path', 'value'],
		run: ({ input, named, paths, rules, unnamed }) => {
			// what comes in can set more parameters
			if (input || paths.length !== 1) refuse();

			checkRead(paths[0], rules, true);
			writes(named.get('destination') ?? unnamed.at(-1), rules);

			// `Copy-Item a` without a place to go to
			if (!named.has('destination') && unnamed.at(-1) === paths[0]) refuse();

			return DATA;
		}
	},
	'foreach-object': {
		blocks: true,
		params: params('', ''),
		positional: [],
		run: ({ blockValues, input }) => 
			// of two blocks the first one runs before there is a $_
			input && blockValues.length === 1 ? unsure(blockValues[0]) : refuse()
	},
	'format-list': FORMAT,
	'format-table': FORMAT,
	'get-childitem': LIST,
	'get-content': {
		params: params('path literalpath', `${CONTENT_PARAMS} totalcount head first tail last readcount`, 'raw force'),
		positional: ['path'],
		run: (call) => {
			readsContent(call);

			return DATA;
		}
	},
	'get-date': { params: params('', 'format date'), positional: ['value'], run: () => DATA },
	'get-filehash': {
		params: params('path literalpath', 'algorithm'),
		positional: ['path', 'value'],
		run: (call) => {
			readsContent(call);

			return OBJECTS;
		}
	},
	'get-item': {
		params: params('path literalpath', 'filter include exclude', 'force'),
		positional: ['path'],
		run: (call) => lists(call, false)
	},
	'get-location': { params: params('', ''), positional: [], run: () => OBJECTS },
	'get-process': { params: params('', 'name id'), positional: ['value'], run: () => OBJECTS },
	'group-object': {
		blocks: true,
		params: params('', 'property', 'noelement'),
		positional: ['value'],
		run: () => OBJECTS
	},
	'import-csv': {
		params: params('path literalpath', 'delimiter header encoding'),
		positional: ['path', 'value'],
		run: (call) => {
			readsContent(call);

			return OBJECTS;
		}
	},
	'join-path': {
		params: params('', 'path childpath'),
		positional: ['value'],
		run: ({ input, named, unnamed }) => {
			const rest = [...unnamed];
			const folder = named.get('path') ?? rest.shift();
			const name = named.get('childpath') ?? rest.shift();

			if (input || !folder || !name || rest.length > 0) return DATA;

			const folders = oneText(folder);
			const names = oneText(name);

			return folders?.length === 1 && names?.length === 1
				? { kind: 'text', values: [`${folders[0]}\\${names[0]}`] }
				: DATA;
		}
	},
	'measure-object': {
		params: params('', 'property', 'line word character sum average maximum minimum'),
		positional: ['value'],
		run: () => OBJECTS
	},
	'new-item': {
		params: params('', 'path itemtype value', 'force'),
		positional: ['value'],
		run: ({ input, named, rules, unnamed }) => {
			const type = named.get('itemtype');

			// what comes in can have a Name that leads elsewhere
			if (input) refuse();

			// a link would lead out of the folder
			if (type && !onlyText(type).every((name) => /^(?:file|directory)$/i.test(name))) refuse();

			writes(named.get('path') ?? unnamed[0], rules);

			return DATA;
		}
	},
	'out-file': {
		params: params('', 'filepath literalpath encoding width inputobject', 'append force nonewline'),
		positional: ['value'],
		run: ({ named, rules, unnamed }) => {
			writes(named.get('filepath') ?? named.get('literalpath') ?? unnamed[0], rules);

			return DATA;
		}
	},
	'out-null': { params: params('', ''), positional: [], run: () => DATA },
	'out-string': { params: params('', 'width', 'stream'), positional: [], run: () => DATA },
	'resolve-path': {
		params: params('path literalpath', '', 'relative'),
		positional: ['path'],
		run: (call) => lists(call, false)
	},
	'select-object': {
		params: params('', 'property expandproperty excludeproperty first last skip skiplast index', 'unique'),
		positional: ['value'],
		run: (call) => {
			const input = passes(call);
			const expanded = call.named.get('expandproperty');

			// a computed property can be called Path, and the next command would open it
			if (call.hasTable) return OBJECTS;

			if (!expanded) return unsure(input);

			return join(onlyText(expanded).map((name) => property(input, name.toLowerCase())));
		}
	},
	'select-string': {
		params: params(
			'path literalpath',
			'pattern context encoding include exclude',
			'simplematch casesensitive allmatches quiet list notmatch raw noemphasis'
		),
		positional: ['value', 'path'],
		run: (call) => {
			if (call.paths.length > 0) call.paths.forEach((path) => checkRead(path, call.rules, true));
			else if (!call.input || call.input.kind === 'objects' || call.input.kind === 'unnamed') refuse();

			// what it found tells the file
			return call.paths.length > 0 || call.input?.kind === 'files' ? FILES : DATA;
		}
	},
	'set-content': WRITE_CONTENT,
	'set-location': {
		params: params('', 'path literalpath'),
		positional: ['value'],
		run: ({ isTop, named, rules, unnamed }) => {
			const target = onlyText(named.get('path') ?? named.get('literalpath') ?? unnamed[0]);

			// `cd ..` in a loop goes up again and again
			if (!isTop || target.length !== 1 || hasWildcard(target[0]) || !rules.enter(target[0])) refuse();

			return DATA;
		}
	},
	'sort-object': {
		blocks: true,
		params: params('', 'property top bottom', 'descending unique casesensitive'),
		positional: ['value'],
		run: passes
	},
	'split-path': {
		params: params('', 'path literalpath', 'parent leaf leafbase extension qualifier noqualifier'),
		positional: ['value'],
		run: () => DATA
	},
	'test-path': {
		params: params('path literalpath', 'pathtype'),
		positional: ['path'],
		run: (call) => {
			lists(call, false);

			return DATA;
		}
	},
	'where-object': {
		blocks: true,
		params: params('', 'property value eq ne gt ge lt le like notlike match notmatch contains notcontains in notin', 'not'),
		positional: ['value'],
		run: (call) => {
			if (call.blockValues.length > 1) refuse();

			return call.input?.kind === 'unnamed' && namesFiles(call.block, call.rules) ? FILES : passes(call);
		}
	},
	'write-host': {
		params: params('', 'object foregroundcolor backgroundcolor separator', 'nonewline'),
		positional: ['value'],
		run: () => DATA
	},
	'write-output': {
		params: params('', 'inputobject', 'noenumerate'),
		positional: ['value'],
		run: ({ input, named, unnamed }) => (input ? unsure(input) : join([...unnamed, ...named.values()]))
	}
};

COMMANDS['add-content'] = WRITE_CONTENT;

const ALIASES: Record<string, string> = {
	'%': 'foreach-object',
	'?': 'where-object',
	ac: 'add-content',
	cat: 'get-content',
	cd: 'set-location',
	chdir: 'set-location',
	compare: 'compare-object',
	copy: 'copy-item',
	cp: 'copy-item',
	cpi: 'copy-item',
	diff: 'compare-object',
	dir: 'get-childitem',
	echo: 'write-output',
	fl: 'format-list',
	foreach: 'foreach-object',
	ft: 'format-table',
	gc: 'get-content',
	gci: 'get-childitem',
	gi: 'get-item',
	gl: 'get-location',
	gps: 'get-process',
	group: 'group-object',
	ls: 'get-childitem',
	md: 'new-item',
	measure: 'measure-object',
	mkdir: 'new-item',
	ni: 'new-item',
	ps: 'get-process',
	pwd: 'get-location',
	rvpa: 'resolve-path',
	select: 'select-object',
	sl: 'set-location',
	sls: 'select-string',
	sort: 'sort-object',
	type: 'get-content',
	where: 'where-object',
	write: 'write-output'
};
const OPERATORS = new Set(
	words(
		'eq ne gt ge lt le like notlike match notmatch contains notcontains in notin replace split join'
	).flatMap((name) => [name, `c${name}`, `i${name}`])
);

for (const name of ['and', 'or', 'xor', 'f', 'band', 'bor']) OPERATORS.add(name);

/** Of these only a string has each, so none can act on a file. */
const METHODS = new Set(
	words('trim trimstart trimend tostring substring tolower toupper startswith endswith contains split indexof lastindexof padleft padright')
);
/** A file has a method `Replace` too: it is only for what is a string, as these properties of files are. */
const STRING_PROPERTIES = new Set(words('name fullname line path basename extension directoryname filename'));
/** Names PowerShell gives a meaning of its own. */
const RESERVED_NAME =
	/^(?:_|ps.*|.*preference|args|error|event.*|execution.*|false|foreach|home|host|input|is.*|lastexitcode|matches|maximum.*|my.*|nested.*|null|ofs|output.*|pid|profile|pwd|sender|shell.*|source.*|stack.*|switch|this|true|env|function|alias|variable|global|local|script|private|using)$/i;
const BAREWORD = /[A-Za-z0-9_.\\/:*?+=~-]/;
const MAX_DEPTH = 24;

class Script {
	private at = 0;
	/** What `$_` is, innermost last. */
	private readonly current: Value[] = [];
	private depth = 0;
	private readonly rules: PowerShellRules;
	private readonly source: string;
	private readonly variables = new Map<string, Value>();

	private get next(): string {
		return this.source[this.at] ?? '';
	}

	check(): void {
		this.statements('');

		if (this.at < this.source.length) refuse();
	}

	constructor(source: string, rules: PowerShellRules) {
		this.source = source;
		this.rules = rules;
	}

	/** One argument of a command, with what follows it after commas. */
	private argument(input: Value | null = null, call?: Call): Value {
		const values: Value[] = [];

		for (;;) {
			this.skip();
			values.push(this.argumentItem(input, call));

			if (!this.isEnd()) refuse();

			this.skip();

			if (this.next !== ',') return join(values);

			this.at++;
		}
	}

	private argumentItem(input: Value | null, call?: Call): Value {
		const { next } = this;

		if (next === "'" || next === '"') return this.string();

		if (next === '(') return this.postfix(this.group());

		if (next === '@') {
			if (this.source[this.at + 1] === '(') return this.postfix(this.group());

			if (call) call.hasTable = true;

			return this.table(input);
		}

		if (next === '$') {
			const start = this.variable();

			if (!/[\\/]/.test(this.next)) return this.postfix(start);

			// `$folder\name`
			const value = start;
			const rest = this.bareword();
			const folders = oneText(value);

			return folders ? this.oneOf(folders.map((folder) => folder + rest)) : DATA;
		}

		if (next === '-' && !/[\d.]/.test(this.source[this.at + 1] ?? '')) refuse();

		return this.literal(this.bareword());
	}

	/** Once only: in a loop, a later value would be there for what stands before it. */
	private assign(name: string, value: Value): void {
		const key = name.toLowerCase();

		if (RESERVED_NAME.test(key)) refuse();

		// text that is not known stays that
		const before = this.variables.get(key);

		if (before && (before.kind !== 'data' || value.kind !== 'data')) refuse();

		this.variables.set(key, value);
	}

	private bareword(): string {
		const start = this.at;

		while (this.next && BAREWORD.test(this.next)) this.at++;

		if (this.at === start) refuse();

		return this.source.slice(start, this.at);
	}

	private block(): Value {
		const known = new Set(this.variables.keys());

		this.expect('{');

		const value = this.statements('}');

		this.expect('}');
		this.forget(known);

		return value;
	}

	private blockFor(input: Value | null): Value {
		this.current.push(each(input ?? refuse()));

		const value = this.block();

		this.current.pop();

		return value;
	}

	private command(input: Value | null): Value {
		const written = this.take(/[a-z][a-z0-9-]*|[%?]/) ?? refuse();
		const word = written[0].toLowerCase();

		if (!this.isEnd() && !(this.next === '{' && /^(?:[%?]|foreach|where)/.test(word))) refuse();

		if (word === 'git') return this.git();

		const name = ALIASES[word] ?? word;
		const spec = Object.hasOwn(COMMANDS, name) ? COMMANDS[name] : refuse();
		const call: Call = {
			block: '',
			blockValues: [],
			hasTable: false,
			input,
			isTop: this.depth === 1,
			named: new Map(),
			paths: [],
			rules: this.rules,
			switches: new Set(),
			unnamed: []
		};

		let isRedirected = false;

		for (;;) {
			this.skip();

			if (this.redirection()) {
				isRedirected = true;

				continue;
			}

			if (this.next === '' || '|;)}'.includes(this.next)) break;

			if (this.next === '{') {
				if (!spec.blocks) refuse();

				const start = this.at + 1;

				call.blockValues.push(this.blockFor(input));
				call.block = this.source.slice(start, this.at - 1);

				if (!this.isEnd()) refuse();

				continue;
			}

			const param = this.take(/-([a-z]+)(?=[\s:|;)}]|$)/);

			if (param) {
				const key = param[1].toLowerCase();
				const kind = Object.hasOwn(spec.params, key) ? spec.params[key] : refuse();

				if (kind === 'switch') {
					if (this.next === ':') refuse();

					call.switches.add(key);

					continue;
				}

				if (call.named.has(key)) refuse();

				if (this.next === ':') this.at++;

				this.skip();

				// `Sort-Object -Property { $_.x }`
				if (this.next === '{' && spec.blocks) {
					this.blockFor(input);

					continue;
				}

				const value = this.argument(input, call);

				call.named.set(key, value);

				if (kind === 'path') call.paths.push(value);

				continue;
			}

			const place = call.unnamed.length + (name === 'select-string' && call.named.has('pattern') ? 1 : 0);
			const kind = spec.positional[Math.min(place, spec.positional.length - 1)] ?? refuse();
			const value = this.argument(input, call);

			call.unnamed.push(value);

			if (kind === 'path') call.paths.push(value);
		}

		if (name === 'select-string') {
			// what has no name is a path when the pattern is named, also when that comes later
			if (call.named.has('pattern')) {
				for (const value of call.unnamed) if (!call.paths.includes(value)) call.paths.push(value);
			} else if (call.unnamed.length === 0) refuse();
		}

		const value = spec.run(call);

		return isRedirected ? unsure(value) : value;
	}

	/** `for ($i = 0; $i -lt 10; $i++) { }` */
	private countingLoop(): Value {
		const known = new Set(this.variables.keys());
		const name = (this.take(/\$([a-z][a-z0-9_]*)\s*=(?!=)/) ?? refuse())[1];

		this.skip();
		this.expression();
		this.assign(name, DATA);
		this.expect(';');
		this.skip();
		this.expression();
		this.expect(';');
		this.skip();

		const changed = this.take(/\$([a-z][a-z0-9_]*)\s*(?:\+\+|--|[+-]=\s*\d+)\s*(?=\))/) ?? refuse();

		if (changed[1].toLowerCase() !== name.toLowerCase()) refuse();

		this.expect(')');

		const value = unsure(this.block());

		this.forget(known);

		return value;
	}

	private expect(text: string): void {
		this.skip();

		if (!this.source.startsWith(text, this.at)) refuse();

		this.at += text.length;
	}

	private expression(): Value {
		const values: Value[] = [];

		let isList = true;

		for (;;) {
			this.skip();

			if (this.take(/-(?:not|split|join|isplit|csplit)(?=[\s($'"@])/) || this.take(/[-+](?=[\d.])/)) {
				isList = false;

				continue;
			}

			if (this.take(/\[(?:int|long|double|string|char|bool)(?:\[\])?\]/)) {
				isList = false;

				continue;
			}

			values.push(this.operand());
			this.skip();

			if (this.take(/,/)) continue;

			const operator = this.take(/\.\.|[+*/](?![+=])|-(?![-=a-z])|%(?=\s*[\d$(])/) ?? this.operatorWord();

			if (!operator) break;

			isList = false;
		}

		const value = join(values);

		if (isList) return value;

		// `$files -match 'x'` gives files again
		return value.kind === 'data' || value.kind === 'text' ? DATA : OBJECTS;
	}

	/** Outside of a block that may not run, what it sets may be empty. */
	private forget(known: ReadonlySet<string>): void {
		for (const [name, value] of this.variables) {
			if (!known.has(name)) this.variables.set(name, unsure(value));
		}
	}

	private git(): Value {
		const parts = ['git'];

		for (;;) {
			this.skip();

			if (this.redirection()) continue;

			if (this.next === '' || '|;)}'.includes(this.next)) break;

			const quoted = this.next === '"' || this.next === "'";
			const value = quoted ? this.string() : { kind: 'text' as const, values: [(this.take(/[a-z0-9_.\\/:=~+-]+/) ?? refuse())[0]] };
			const [text, ...others] = onlyText(value);

			if (others.length > 0 || !this.isEnd() || this.next === ',' || text === '' || /["'`|&;<>^%!$(){}\s]/.test(text) || this.rules.isSensitive(text)) {
				refuse();
			}

			parts.push(text);
		}

		if (!this.rules.isGitReadOnly(parts.join(' '))) refuse();

		return DATA;
	}

	/** `( )`, `@( )` or `$( )`. */
	private group(): Value {
		if (this.next === '(') {
			this.at++;

			if (++this.depth > MAX_DEPTH) refuse();

			const value = this.pipeline();

			this.depth--;
			this.expect(')');

			return value;
		}

		this.at += 2;

		const value = this.statements(')');

		this.expect(')');

		return value;
	}

	/** An argument ends here. */
	private isEnd(): boolean {
		return this.next === '' || ' \t|;,)}'.includes(this.next);
	}

	private literal(text: string): Value {
		if (this.rules.isSensitive(text)) refuse();

		return { kind: 'text', values: [text] };
	}

	private oneOf(texts: string[]): Value {
		if (texts.length > 100 || texts.some((text) => this.rules.isSensitive(text))) refuse();

		return { isOne: true, kind: 'text', values: texts };
	}

	private operand(): Value {
		const { next } = this;

		if (/\d|\./.test(next)) {
			if (!this.take(/(?:\d+(?:\.\d+)?|\.\d+)(?:[kmg]b)?(?![\w.]|$)|(?:\d+(?:\.\d+)?|\.\d+)(?:[kmg]b)?(?=\.\.|$)/)) refuse();

			return DATA;
		}

		if (next === "'" || next === '"') return this.postfix(this.string());

		if (next === '$' && this.source[this.at + 1] !== '(') return this.postfix(this.variable());

		if (next === '(' || ((next === '$' || next === '@') && this.source[this.at + 1] === '(')) {
			return this.postfix(this.group());
		}

		if (this.take(/\[math\]::(?:round|floor|ceiling|min|max|abs)(?=\()/)) {
			this.parameters();

			return this.postfix(DATA);
		}

		return refuse();
	}

	private operatorWord(): RegExpExecArray | null {
		const start = this.at;
		const match = this.take(/-([a-z]+)(?=[\s($'"@[])/);

		if (match && !OPERATORS.has(match[1].toLowerCase())) {
			this.at = start;
			refuse();
		}

		return match;
	}

	private parameters(): void {
		this.expect('(');
		this.skip();

		if (this.next !== ')') this.expression();

		this.expect(')');
	}

	private pipeline(): Value {
		this.skip();

		let value = /[A-Za-z]/.test(this.next) ? this.command(null) : this.expression();

		for (;;) {
			this.skip();

			if (this.redirection()) {
				value = unsure(value);

				continue;
			}

			if (this.next !== '|') return value;

			this.at++;

			if (this.next === '|') refuse();

			this.skip();
			value = this.command(value);
		}
	}

	/** Properties, a few methods of strings, and places in a list. */
	private postfix(start: Value): Value {
		let value = start;
		let before = '';

		for (;;) {
			if (this.next === '[') {
				this.at++;
				this.expression();
				this.expect(']');
				// one of them, a letter of it, or nothing
				value = unsure(value);

				continue;
			}

			const member = this.take(/\.([a-z][a-z0-9]*)/);

			if (!member) return value;

			const name = member[1].toLowerCase();

			if (this.next === '(') {
				if (!METHODS.has(name) && !(name === 'replace' && (value.kind === 'data' || STRING_PROPERTIES.has(before)))) refuse();

				this.parameters();
				value = DATA;
				// what a method gives is a string, or several
				before = name === 'split' ? '' : 'line';
			} else {
				value = property(value, name);
				before = name;
			}
		}
	}

	/** `2>$null`, `2>&1` and the like, or into a file that may be written. */
	private redirection(): boolean {
		if (this.take(/(?:[1-6*]?>{1,2}\s*\$null|[2-6*]>&1)(?=[\s|;)}]|$)/)) return true;

		if (!this.take(/1?>{1,2}\s*(?=[^\s&>$])/)) return false;

		const target = this.argument();

		if (onlyText(target).length !== 1) refuse();

		writes(target, this.rules);

		return true;
	}

	private skip(): void {
		while (this.next === ' ' || this.next === '\t') this.at++;
	}

	private statement(): Value[] {
		if (
			this.take(
				/\$(?:erroraction|progress|warning)preference\s*=\s*(['"])(?:stop|silentlycontinue|continue|ignore)\1(?=\s*(?:;|$))/
			)
		) {
			return [];
		}

		const assigned = this.take(/\$([a-z][a-z0-9_]*)\s*=(?!=)/);

		if (assigned) {
			this.skip();
			this.assign(assigned[1], this.pipeline());

			return [];
		}

		if (this.take(/foreach\s*\(\s*(?=\$)/)) {
			const name = this.take(/\$([a-z][a-z0-9_]*)\s+in\s+/) ?? refuse();
			const known = new Set(this.variables.keys());

			this.assign(name[1], each(this.pipeline()));
			this.expect(')');

			const value = unsure(this.block());

			this.forget(known);

			return [value];
		}

		if (this.take(/for\s*\(\s*(?=\$)/)) return [this.countingLoop()];

		if (this.take(/if\s*\(/)) {
			const values: Value[] = [];

			this.pipeline();
			this.expect(')');
			values.push(this.block());

			for (;;) {
				if (this.take(/\s*elseif\s*\(/)) {
					this.pipeline();
					this.expect(')');
					values.push(this.block());
				} else if (this.take(/\s*else(?=\s*\{)/)) {
					values.push(this.block());

					break;
				} else break;
			}

			return values.map(unsure);
		}

		return [this.pipeline()];
	}

	private statements(end: string): Value {
		const values: Value[] = [];

		if (++this.depth > MAX_DEPTH) refuse();

		for (;;) {
			this.skip();

			if (this.next === ';') {
				this.at++;

				continue;
			}

			if (this.next === end) break;

			values.push(...this.statement());

			const isBlock = this.source[this.at - 1] === '}';

			this.skip();

			if (this.next !== ';' && this.next !== end && !isBlock) refuse();
		}

		this.depth--;

		return join(values);
	}

	private string(): Value {
		const quote = this.next;

		/** What it can be, or null when that is not known. */
		let texts: string[] | null = [''];

		const add = (part: string) => {
			texts = texts?.map((text) => text + part) ?? null;
		};

		this.at++;

		for (;;) {
			const { next } = this;

			if (next === '') refuse();

			if (next === quote) {
				this.at++;

				if (this.next !== quote) break;

				add(quote);

				this.at++;

				continue;
			}

			if (quote === '"' && next === '`') {
				const escaped = (this.take(/`([nrt0"$`])/) ?? refuse())[1];

				add(/["$`]/.test(escaped) ? escaped : ' ');

				continue;
			}

			if (quote === '"' && next === '$') {
				if (this.source[this.at + 1] === '(') {
					this.group();
					texts = null;

					continue;
				}

				// `$1` is a variable too
				if (/[^\s"'\\/.,;|)*+=-]/.test(this.source[this.at + 1] ?? '')) {
					const parts = oneText(this.variable());

					texts = parts && (texts?.flatMap((text) => parts.map((part) => text + part)) ?? null);

					if (texts && texts.length > 100) refuse();

					continue;
				}
			}

			add(next);

			this.at++;
		}

		return texts ? this.oneOf(texts) : DATA;
	}

	/** `@{N='Name';E={$_.Length}}` */
	private table(input: Value | null): Value {
		if (!this.take(/@\{/)) refuse();

		for (;;) {
			this.skip();

			if (this.next === ';') {
				this.at++;

				continue;
			}

			if (this.next === '}') break;

			if (!this.take(/(?:[a-z]+|'[a-z]+')\s*=\s*/)) refuse();

			if (this.next === '{') this.blockFor(input);
			else this.expression();

			this.skip();

			if (this.next !== ';' && this.next !== '}') refuse();
		}

		this.at++;

		return DATA;
	}

	private take(pattern: RegExp): RegExpExecArray | null {
		const sticky = new RegExp(pattern.source, 'iy');

		sticky.lastIndex = this.at;

		const match = sticky.exec(this.source);

		if (match) this.at += match[0].length;

		return match;
	}

	private variable(): Value {
		const match = this.take(/\$\{([a-z_][a-z0-9_]*)\}/) ?? this.take(/\$([a-z_][a-z0-9_]*)(?![\w:?\u0080-\uffff])/);
		const name = (match ?? refuse())[1].toLowerCase();

		if (name === '_' || name === 'psitem') return this.current.at(-1) ?? refuse();

		if (name === 'true' || name === 'false' || name === 'null') return DATA;

		return this.variables.get(name) ?? refuse();
	}
}

/** Whether all the script does is allowed by the rules. */
export function isPowerShellAllowed(script: string, rules: PowerShellRules): boolean {
	// other quotes, dashes and spaces count for PowerShell too, and are not looked for here
	if (script.length > 8000 || /[^\x20-\x7e\u00a1-\u167f\u1681-\u180d\u180f-\u1fff\u3040-\ud7ff]/.test(script)) return false;

	if (!script.trim() || rules.isSensitive(script)) return false;

	try {
		new Script(script, rules).check();

		return true;
	} catch (error) {
		if (error instanceof Refused) return false;

		throw error;
	}
}

const CALL =
	/^(?:powershell|pwsh)(?:\.exe)?((?:\s+-(?:noprofile|nop|nologo|noninteractive|noni|(?:executionpolicy|ep|ex)\s+(?:bypass|remotesigned|unrestricted|restricted|allsigned)))*)\s+-(?:command|c)\s+(\S[\s\S]*)$/i;

/**
 * The script of a `powershell -Command ...` as PowerShell gets it from cmd.exe, or null when that cannot be told.
 * `segment` is one command of a line, as cmd.exe splits it.
 */
export function powerShellScriptOf(segment: string): string | null {
	const written = CALL.exec(segment.trim())?.[2].trim();

	if (!written) return null;

	if (!written.includes('"')) return /[()<>;=,`']/.test(written) ? null : written;

	// one argument in quotes, in which \" is a quote; a second backslash would change that
	const inner = /^"((?:[^"\\]|\\(?!["\\]*")|\\")*)"$/.exec(written)?.[1];

	return inner === undefined || /\\\\+"/.test(written) ? null : inner.replace(/\\"/g, '"');
}
