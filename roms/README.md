# roms/

Put a dump of **your own** cartridge here, e.g. `roms/red.gb`
(dumped with a cartridge reader such as GBxCart). Do not download ROMs from the internet.

Everything in this folder except this file is git-ignored. Never commit,
upload or share the ROM, save states or recorded frames.

Expected: Pokémon Red or Blue (English, Game Boy). Check with
`uv run python scripts/verify_ram.py --rom roms/red.gb`, which prints the
cartridge title and SHA-1.
